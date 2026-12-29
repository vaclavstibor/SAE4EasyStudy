#!/usr/bin/env python3
"""
Headless QA walkthrough of the SAE steering participant flow.

Drives one participant through the study intro, preference elicitation, every
approach (steering iterations, approach questionnaire), the final questionnaire
and the finish page. At each key state it saves full-page screenshots at several
widths, and it logs browser console errors, page errors and failed requests.
See qa/README.md for the setup.

Three approaches (qa/configs/study_s_t_c.json: sliders, text, clicks): the walk also marks movies "more / less like
this" in the click block (C), checks its read-only bars, undo of a mark and that a mark never selects, checks in
every block that a round without change shows the no-change note and that no list repeats a movie of the block,
and ranks the three approaches on the final page (it first makes a tie and checks the page clears it).

The study config (qa/configs/study_s_vs_t.json: sliders vs text-only) adds a goal page
before every block, read-only sliders in the text-only block and a final page with a recall
aid and forced choices; the walk types a goal, types text requests and checks that the
read-only sliders show exactly the values that act, answers the questionnaires, makes the
forced choices and (with --check-events) asserts the per-type event counts and that the
export maps the A/B answers back to the conditions.

Usage:
    # Join an existing study
    python qa/walkthrough.py --base-url http://localhost:5055 --join-url '<join link>'
    # Create a study from a settings JSON first (admin account from the env)
    QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \\
        python qa/walkthrough.py --base-url http://localhost:5055 \\
        --config qa/configs/study_s_vs_t.json

    # The same walk without a server (no torch, no port): the app answers in-process with the stubbed recommender
    # of qa/ui_inprocess.py; see qa/README.md, "In-process, without a server"
    QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \\
        python qa/walkthrough.py --inprocess --config qa/configs/study_s_t_c.json --check-events

Output: qa/screenshots/<NN_step>_<width>.png and qa/screenshots/console.json (with --check-events also
event_export.zip, the anonymised export it checked).
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

try:
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit(
        "Playwright is missing. Install it into the app venv:\n"
        "  uv pip install --python ./server/.venv39/bin/python playwright\n"
        "  ./server/.venv39/bin/python -m playwright install chromium"
    )

QA_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = QA_DIR / "screenshots"
DEFAULT_CONFIG = QA_DIR / "configs" / "study_s_vs_t.json"
DEFAULT_WIDTHS = "375,768,1280,1920"
TEXT_REQUEST = "less superhero, more feel-good"
TEXT_REQUEST_2 = "a bit more drama, no horror at all"  # a second request must replace the first
GOAL_TEXT = "QA goal: something light and funny for a Friday evening"
# Forced choices clicked on the final page (field -> the label the walkthrough picks).
FORCED_CHOICES = {"f1_preference": "A", "f2_better_recs": "B", "f3_more_control": "A", "f4_easier": "B"}
# Rankings clicked on the three-way final page (criterion -> the labels best first).
RANK_CHOICES = {"r1_preference": "ABC", "r2_better_recs": "BCA", "r3_more_control": "CAB", "r4_easier": "ACB"}
NO_CHANGE_TEXT = "Nothing was changed in this round"
# The recall aid's line per condition (study option recall_steering_line; server/plugins/steering/service/recall.py).
RECALL_LINES = {"sliders": "You steered by moving sliders.", "text": "You steered by typing a request.",
                "examples": "You steered by marking movies as more or less like this."}

# Heights stay >= 720 so only the width can trip the study's minimum-resolution gate.
HEIGHTS = {375: 812, 768: 1024, 1280: 800, 1920: 1080}
# The flow is driven at a desktop size; the gate blocks clicks below 1280 px.
DRIVE_VIEWPORT = {"width": 1440, "height": 900}
MAX_PAGES = 20
MAX_ITERATIONS = 12

CSRF_PATTERNS = (
    r'name="csrf_token"\s+value="([^"]+)"',
    r'csrfToken\s*[:=]\s*"([^"]+)"',
    r"X-CSRFToken'\s*:\s*'([^']+)'",
    r"CSRF_TOKEN\s*=\s*'([^']+)'",
)

HIDE_GATE_JS = """hide => {
    const old = document.getElementById('qa-hide-gate');
    if (old) old.remove();
    if (!hide) return;
    const style = document.createElement('style');
    style.id = 'qa-hide-gate';
    style.textContent = '#resolutionOverlay{display:none !important}';
    document.head.appendChild(style);
}"""

# Middle answer for every Likert group, first real option for selects, a short
# text for required free-text fields. Attention checks will usually fail.
FILL_QUESTIONNAIRE_JS = """() => {
    const form = document.getElementById('questionnaireForm');
    if (!form) return null;
    const groups = {};
    form.querySelectorAll('input[type=radio]').forEach(r => {
        (groups[r.name] = groups[r.name] || []).push(r);
    });
    Object.values(groups).forEach(radios => {
        if (radios.some(r => r.checked)) return;  // already chosen explicitly
        const pick = radios[Math.floor(radios.length / 2)];
        pick.checked = true;
        pick.dispatchEvent(new Event('change', { bubbles: true }));
    });
    let selects = 0;
    form.querySelectorAll('select').forEach(sel => {
        const opt = Array.from(sel.options).find(o => o.value);
        if (opt) {
            sel.value = opt.value;
            sel.dispatchEvent(new Event('change', { bubbles: true }));
            selects += 1;
        }
    });
    form.querySelectorAll('input[type=checkbox][required]').forEach(c => { c.checked = true; });
    form.querySelectorAll('textarea[required], input[type=text][required]').forEach(t => {
        if (!t.value) t.value = 'QA walkthrough';
    });
    form.querySelectorAll('input[type=number][required]').forEach(t => {
        if (!t.value) t.value = t.min || '1';
    });
    return { radio_groups: Object.keys(groups).length, selects };
}"""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "x"


def parse_widths(raw):
    widths = []
    for part in str(raw).split(","):
        part = part.strip()
        if part:
            widths.append(int(part))
    return widths or [int(w) for w in DEFAULT_WIDTHS.split(",")]


def extract_csrf(html):
    for pattern in CSRF_PATTERNS:
        match = re.search(pattern, html or "")
        if match:
            return match.group(1)
    return ""


def safe_json(response):
    try:
        return response.json()
    except Exception:
        return {}


def short(exc):
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0] if text else ''}"


class Walkthrough:
    def __init__(self, args):
        self.args = args
        self.inproc = None             # --inprocess: the Flask app answers in this process (qa/ui_inprocess.py)
        self.base = args.base_url.rstrip("/")
        self.out = Path(args.out)
        self.widths = parse_widths(args.widths)
        self.slow_ms = int(args.timeout * 1000)
        self.counter = 0
        self.navigations = 0
        self.step_name = "setup"
        self.name_to_id = {}
        self.sig_to_id = {}
        self.label_to_condition = {}   # the participant's letter ("A") -> config approach id
        self.current_label = ""
        self.approach_naming = "letters"   # study option: "letters" (Approach A, B, C) or "names" (the configured names)
        self.id_to_name = {}           # config approach id -> configured name
        self.label_to_name = {}        # the participant's letter -> the name the pages show for it
        self.text_requests = 0
        self.clause_removals = 0
        self.early_finishes = 0
        self.example_marks = 0         # marks clicked in the click block (C), undo included
        self.c_requests = 0            # Get Recommendations in the click block
        self.no_change_lists = 0       # lists that followed a round without change (the note must show)
        self.slider_screens = []       # per list of a slider block: the sliders the page showed (the exposure record)
        self.searches = []             # per concept search: the result cards the page showed
        self.n_models = 2
        self.neutral_expected = False
        self.require_goal = False
        self.goal_typed = {}
        self.id_to_sig = {}            # config approach id -> sliders / text / examples / hybrid
        self.recall_steering_line = False
        self.text_examples = True
        self.seen_questionnaires = set()
        self.log = {
            "base_url": self.base,
            "join_url": None,
            "started": datetime.now(timezone.utc).isoformat(),
            "finished": None,
            "widths": self.widths,
            "drive_viewport": DRIVE_VIEWPORT,
            "resolution_gate_hidden_in_screenshots": not args.show_resolution_gate,
            "issues": [],
            "console": [],
            "page_errors": [],
            "dialogs": [],
            "failed_requests": [],
            "http_errors": [],
            "api": [],
            "screenshots": [],
        }

    # ------------------------------------------------------------------ logging

    def issue(self, what, detail=""):
        self.log["issues"].append({"step": self.step_name, "what": what, "detail": detail})
        print(f"[qa] ! {self.step_name}: {what} {detail}".rstrip(), flush=True)

    def api(self, endpoint, status, summary):
        self.log["api"].append(
            {"step": self.step_name, "endpoint": endpoint, "http": status, "summary": summary}
        )

    @contextmanager
    def step(self, name):
        self.step_name = name
        print(f"[qa] {name}", flush=True)
        try:
            yield
        except Exception as exc:
            # A broken step is logged; the walk goes on from wherever the page is.
            self.issue("step failed", short(exc))

    def watch(self, page):
        page.on("console", self._on_console)
        page.on(
            "pageerror",
            lambda err: self.log["page_errors"].append(
                {"step": self.step_name, "message": str(err)}
            ),
        )
        page.on(
            "requestfailed",
            lambda req: self.log["failed_requests"].append(
                {
                    "step": self.step_name,
                    "method": req.method,
                    "url": req.url,
                    "failure": req.failure,
                }
            ),
        )
        page.on("response", self._on_response)
        page.on("dialog", self._on_dialog)

    def _on_console(self, msg):
        if msg.type not in ("error", "warning"):
            return
        self.log["console"].append(
            {"step": self.step_name, "type": msg.type, "text": msg.text, "location": msg.location}
        )

    def _on_response(self, resp):
        if resp.status >= 400:
            self.log["http_errors"].append(
                {
                    "step": self.step_name,
                    "method": resp.request.method,
                    "url": resp.url,
                    "status": resp.status,
                }
            )

    def _on_navigation(self, page, frame):
        if frame == page.main_frame:
            self.navigations += 1

    def _on_dialog(self, dialog):
        self.log["dialogs"].append(
            {"step": self.step_name, "type": dialog.type, "message": dialog.message}
        )
        dialog.dismiss()

    def save_log(self):
        self.log["finished"] = datetime.now(timezone.utc).isoformat()
        self.log["counts"] = {
            key: len(self.log[key])
            for key in (
                "issues",
                "console",
                "page_errors",
                "dialogs",
                "failed_requests",
                "http_errors",
                "screenshots",
            )
        }
        path = self.out / "console.json"
        path.write_text(json.dumps(self.log, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # -------------------------------------------------------------- page helpers

    def url(self, path):
        return urljoin(self.base + "/", path.lstrip("/"))

    def settle(self, page, idle_ms=8000):
        try:
            page.wait_for_load_state("networkidle", timeout=idle_ms)
        except PlaywrightTimeout:
            pass
        page.wait_for_timeout(self.args.settle_ms)

    def shoot(self, page, label):
        self.counter += 1
        name = f"{self.counter:02d}_{slug(label)}"
        original = page.viewport_size or DRIVE_VIEWPORT
        try:
            page.mouse.move(0, 0)  # no hover tooltip in the shot
            for width in self.widths:
                page.set_viewport_size({"width": width, "height": HEIGHTS.get(width, 900)})
                page.wait_for_timeout(self.args.settle_ms)
                gate = page.evaluate(
                    "() => !!document.querySelector('#resolutionOverlay.show')"
                )
                page.evaluate(HIDE_GATE_JS, bool(gate and not self.args.show_resolution_gate))
                path = self.out / f"{name}_{width}.png"
                page.screenshot(path=str(path), full_page=True, animations="disabled")
                self.log["screenshots"].append(
                    {
                        "step": name,
                        "width": width,
                        "file": path.name,
                        "url": page.url,
                        "resolution_gate_shown": gate,
                    }
                )
        except Exception as exc:
            self.issue(f"screenshot {name} failed", short(exc))
        finally:
            try:
                page.evaluate(HIDE_GATE_JS, False)
                page.set_viewport_size(original)
                page.wait_for_timeout(self.args.settle_ms)
            except Exception:
                pass

    def on_path(self, page, fragment):
        return fragment in urlparse(page.url).path

    # ------------------------------------------------- live server or in-process

    def new_context(self, browser):
        """A browser context; with --inprocess its requests for the app are answered in this process."""
        context = browser.new_context(viewport=DRIVE_VIEWPORT)
        if self.inproc:
            handler = self.inproc["InProcess"](self.inproc["app"], self.log.setdefault("inprocess_errors", []),
                                               redirects="state")
            context.route(self.base + "/**", handler)
            # the Prolific completion link opens an external site after 15 s: never from the container
            context.route("**/*prolific.com/**", lambda route: route.abort())
            self.inproc["handlers"][id(context)] = handler
        return context

    def request(self, page):
        """page.request, or (--inprocess) its stand-in on the context's in-process client (shared cookies)."""
        if self.inproc:
            return self.inproc["InProcessRequest"](self.inproc["handlers"][id(page.context)])
        return page.request

    def start_inprocess(self):
        """--inprocess: build the app with the stubbed recommender of qa/ui_inprocess.py (no torch, no port)."""
        import tempfile

        import ui_inprocess

        work = Path(self.args.work or tempfile.mkdtemp(prefix="walk_inprocess_")).resolve()
        work.mkdir(parents=True, exist_ok=True)
        app = ui_inprocess.build_app(work, Path(self.args.config).resolve())
        self.inproc = {"app": app, "handlers": {}, "work": str(work), "InProcess": ui_inprocess.InProcess,
                       "InProcessRequest": ui_inprocess.InProcessRequest}
        self.base = ui_inprocess.ORIGIN
        self.log["base_url"] = self.base + " (in-process, stubbed recommender: qa/ui_inprocess.py)"
        print("[qa] in-process app (stubbed recommender), databases in %s" % work, flush=True)

    # ------------------------------------------------------------------- admin

    def login(self, page, email, password):
        page.goto(self.url("/login"))
        token = extract_csrf(page.content())
        resp = self.request(page).post(
            self.url("/login"),
            form={"email": email, "password": password, "csrf_token": token},
        )
        return resp.ok and urlparse(resp.url).path.startswith("/administration")

    def signup(self, page, email, password):
        page.goto(self.url("/login"))
        token = extract_csrf(page.content())
        resp = self.request(page).post(
            self.url("/signup"),
            form={"email": email, "password": password, "csrf_token": token},
        )
        return resp.ok and urlparse(resp.url).path.startswith("/login")

    def create_study(self, browser):
        """Log in as admin, post the settings JSON as the create form does, return the
        join URL. The create request also runs the plugin's initialization."""
        email = os.environ.get("QA_ADMIN_EMAIL", "")
        password = os.environ.get("QA_ADMIN_PASSWORD", "")
        context = self.new_context(browser)
        page = context.new_page()
        page.set_default_timeout(self.args.action_timeout * 1000)
        self.watch(page)
        join_url = None
        try:
            with self.step("admin login"):
                ok = self.login(page, email, password)
                if not ok and os.environ.get("QA_SIGNUP") == "1":
                    if not self.signup(page, email, password):
                        self.issue("signup failed (password must be at least 6 characters)")
                    ok = self.login(page, email, password)
                if not ok:
                    self.issue("admin login failed", "set QA_SIGNUP=1 to create the account")
                    return None

            token = ""
            with self.step("admin create form"):
                page.goto(self.url("/sae_steering/create"))
                self.settle(page)
                self.shoot(page, "admin_create_form")
                token = extract_csrf(page.content())

            with self.step("create study"):
                conf = json.loads(Path(self.args.config).read_text(encoding="utf-8"))
                if self.args.prolific_code:
                    conf["prolific_code"] = self.args.prolific_code
                # the steering page's look is a study setting (console, 2026-12-02): through the real create route
                conf["steering_theme"] = getattr(self.args, "skin", "light")
                before = {
                    s["id"] for s in self.request(page).get(self.url("/existing-user-studies")).json()
                }
                resp = self.request(page).post(
                    self.url("/create-user-study"),
                    data=json.dumps({"parent_plugin": "sae_steering", "config": conf}),
                    headers={"Content-Type": "application/json", "X-CSRFToken": token},
                    timeout=self.slow_ms,
                )
                if not resp.ok:
                    detail = f"HTTP {resp.status}: {resp.text()[:300]}"
                    self.issue("create-user-study failed", detail)
                    return None
                studies = self.request(page).get(self.url("/existing-user-studies")).json()
                new = [
                    s
                    for s in studies
                    if s["id"] not in before and s["parent_plugin"] == "sae_steering"
                ]
                if not new:
                    self.issue("the new study does not appear in /existing-user-studies")
                    return None
                study = max(new, key=lambda s: s["id"])
                if study.get("error"):
                    tail = study["error"].strip().splitlines()[-1]
                    self.issue("study initialization error", tail)
                if study.get("initialized") and not study.get("active"):
                    self.request(page).post(
                        self.url("/user-study-active"),
                        data=json.dumps({"user_study_id": study["id"], "active": True}),
                        headers={"Content-Type": "application/json", "X-CSRFToken": token},
                    )
                join_url = urljoin(self.base + "/", study["join_url"])
                print(f"[qa] created study id={study['id']} join={join_url}", flush=True)
        finally:
            context.close()
        return join_url

    # ------------------------------------------------------------- participant

    def participate(self, browser, join_url):
        if self.args.prolific_pid:  # the Prolific entry path: the ids Prolific appends to the study URL
            join_url += "&PROLIFIC_PID=%s&STUDY_ID=walkstudy&SESSION_ID=walksession" % self.args.prolific_pid
        context = self.new_context(browser)
        page = context.new_page()
        page.set_default_timeout(self.args.action_timeout * 1000)
        self.watch(page)
        page.on("framenavigated", lambda frame: self._on_navigation(page, frame))
        try:
            with self.step("join"):
                page.goto(join_url, wait_until="domcontentloaded", timeout=self.slow_ms)

            with self.step("study intro"):
                page.wait_for_selector("#startStudyButton")
                self.settle(page)
                self.shoot(page, "intro")
                page.check("#consentCheckbox")
                page.click("#startStudyButton")
                page.wait_for_url(
                    lambda u: "/preference-elicitation" in u, timeout=self.slow_ms
                )

            with self.step("elicitation"):
                self.elicitation(page)

            if self.args.two_tabs:
                with self.step("two tabs"):
                    self.two_tabs(context, page)

            self.walk_pages(page)
        finally:
            context.close()

    def two_tabs(self, context, page):
        """Second tab on the same participation; both tabs click movie cards at once."""
        page.wait_for_selector(".movie-card")
        other = context.new_page()
        other.set_default_timeout(self.args.action_timeout * 1000)
        other.goto(page.url, wait_until="domcontentloaded", timeout=self.slow_ms)
        other.wait_for_selector(".movie-card")
        for i in range(3):
            page.locator(".movie-card").nth(i).click()
            other.locator(".movie-card").nth(i + 3).click()
        page.wait_for_timeout(2500)  # let both queues flush
        other.close()

    def elicitation(self, page):
        n = self.args.movies
        page.wait_for_function(
            "n => document.querySelectorAll('.movie-card').length >= n",
            arg=n,
            timeout=self.slow_ms,
        )
        self.settle(page)
        self.shoot(page, "elicitation")
        cards = page.locator(".movie-card")
        for i in range(n):
            cards.nth(i).click()
        self.shoot(page, "elicitation_selected")
        page.click("button[name=finish_elicitation]")
        # show-features builds the profile and the first page of recommendations.
        page.wait_for_url(
            lambda u: "/sae_steering/steering" in u or "/sae_steering/goal" in u, timeout=self.slow_ms
        )

    def walk_pages(self, page):
        approach = 0
        last_label = "approach"
        for _ in range(MAX_PAGES):
            before = self.navigations
            if self.on_path(page, "/sae_steering/goal"):
                self.goal_page(page)
            elif self.on_path(page, "/sae_steering/steering"):
                approach += 1
                if self.args.approaches and approach > self.args.approaches:
                    print(f"[qa] stopping after {self.args.approaches} approach(es)", flush=True)
                    return
                last_label = self.approach_label(page, approach)
                self.steer(page, last_label)
            elif self.on_path(page, "/final-questionnaire"):
                self.questionnaire(page, last_label)
            elif self.on_path(page, "/utils/finish"):
                with self.step("finish"):
                    self.settle(page)
                    self.shoot(page, "finish")
                    html = page.content()
                    if self.args.prolific_pid:
                        want = "submissions/complete?cc=%s" % (self.args.prolific_code or "")
                        if not self.args.prolific_code or want not in html:
                            self.issue("the final page does not redirect to Prolific with the completion code", want)
                    elif page.locator("#participant-code").count() != 1:
                        self.issue("the final page does not show the direct participant code")
                    self.api("finish", None, {"prolific": bool(self.args.prolific_pid),
                                              "code_shown": page.locator("#participant-code").count()})
                return
            else:
                self.step_name = "walk"
                self.issue("unexpected page", page.url)
                self.shoot(page, "unexpected_page")
                return
            if self.navigations == before:
                self.step_name = "walk"
                self.issue("the flow did not move on", page.url)
                return
        self.issue("too many pages, stopping")

    def goal_page(self, page):
        """The goal field before iteration 1: required, at most 200 characters."""
        with self.step("goal"):
            page.wait_for_selector("#goal")
            self.settle(page)
            heading = page.inner_text("#goal-title").strip()
            if self.approach_naming == "names":
                if heading not in self.id_to_name.values():
                    self.issue("the goal page does not show an approach's name", heading)
            elif not re.fullmatch(r"Approach [A-Z]", heading):
                self.issue("the goal page does not show a neutral label", heading)
            self.shoot(page, "goal_page")
            if page.get_attribute("#goal", "maxlength") != "200":
                self.issue("goal field is not limited to 200 characters")
            # empty: the browser refuses the submit (required), the page stays
            page.click("#goalSubmit")
            page.wait_for_timeout(300)
            if not self.on_path(page, "/sae_steering/goal"):
                self.issue("an empty goal was accepted")
            page.fill("#goal", GOAL_TEXT)
            self.goal_typed[heading] = GOAL_TEXT
            with page.expect_navigation(timeout=self.slow_ms):
                page.click("#goalSubmit")

    def approach_label(self, page, index):
        name = ""
        try:
            page.wait_for_selector(".page-header h1", timeout=self.slow_ms)
            name = page.inner_text(".page-header h1").strip()
        except Exception as exc:
            self.issue("approach heading not found", short(exc))
        sig = self.interface_signature(page)
        approach_id = self.name_to_id.get(name) or self.sig_to_id.get(sig) or slug(name or "approach")
        self.note_block(page, ".page-header h1", name, sig, approach_id)
        return f"a{index}_{approach_id}"

    def note_block(self, page, title_selector, name, sig, approach_id):
        """Remember the letter and the name of the block on screen, and check that the name is the right kind: a neutral
        letter label, or (study option approach_naming "names") the configured name of the interface on screen."""
        letter = ""
        try:
            letter = (page.get_attribute(title_selector, "data-label") or "").strip()
        except Exception:
            pass
        if self.approach_naming == "names":
            by_interface = self.sig_to_id.get(sig)
            if name not in self.id_to_name.values():
                self.issue("the steering page does not show an approach's name", name)
            elif by_interface and self.id_to_name.get(by_interface) != name:
                self.issue("the name shown is not the name of the interface on screen",
                           "%r on the %s interface" % (name, sig))
            if not letter:
                self.issue("the steering page does not carry the block's letter", name)
        elif not re.fullmatch(r"Approach [A-Z]", name) and self.neutral_expected:
            self.issue("the steering page does not show a neutral label", name)
        self.current_label = letter or name.replace("Approach ", "")
        self.label_to_condition[self.current_label] = approach_id
        self.label_to_name[self.current_label] = name

    def shown(self, letter):
        """What the pages show for the block with this letter: its name in a study with names, else 'Approach <letter>'."""
        if self.approach_naming == "names" and self.label_to_name.get(letter):
            return self.label_to_name[letter]
        return "Approach %s" % letter

    def interface_signature(self, page):
        """sliders / text / hybrid / examples, read from the page (the neutral label hides the condition)."""
        if page.locator("#example-bars").count() > 0:
            return "examples"
        has_text = page.locator("#text-input").count() > 0
        has_sliders = page.locator("#sliders-container").count() > 0
        read_only = page.locator("#slider-readonly-note").count() > 0
        if has_text and has_sliders and not read_only:
            return "hybrid"
        if has_text:
            return "text"
        return "sliders" if has_sliders else "none"

    # --------------------------------------------------------------- steering

    def steer(self, page, label):
        with self.step(f"{label} initial"):
            page.wait_for_selector(".rec-card", timeout=self.slow_ms)
            self.settle(page)
            badge = page.inner_text("#iteration-badge").strip()
            self.api("page", None, {"approach": label, "badge": badge})
            self.shoot(page, f"{label}_it1_initial")

        clicks = page.locator("#example-bars").count() > 0
        with self.step(f"{label} starting list"):
            self.check_starting_list(page, label, clicks)
        has_text = page.locator("#text-input").count() > 0
        # the text bridge (study T) has no slider grid at all (preregistration section 3)
        bridge = has_text and page.locator("#sliders-container").count() == 0
        if has_text and page.locator("#text-suggestions").count():
            with self.step(f"{label} suggestions"):
                self.suggestions(page, label)

        read_only = page.locator("#slider-readonly-note").count() > 0
        # the block offers sliders by hand: every list's screen must be in the export (sliders-shown)
        offers = not clicks and not bridge and not read_only and page.locator("#sliders-container").count() > 0
        if offers:
            self.note_slider_screen(page, label)
        if not clicks:
            self.check_mode_surface(page, label, has_text, read_only, bridge)
        with self.step(f"{label} shared features"):
            self.check_shared_features(page, label)

        with self.step(f"{label} sliders"):
            if clicks:
                self.check_click_surface(page, label)
                self.mark_movies(page, label)
            elif bridge:
                self.api("slider grid", None, {"sliders": page.locator("input.slider-control").count()})
                if page.locator("input.slider-control").count():
                    self.issue("the text-bridge block shows sliders")
            elif read_only:
                self.check_read_only_sliders(page, label)
            else:
                self.move_sliders(page, label)
                self.check_undo_slider(page, label)
                self.search_concepts(page, label)

        if has_text:
            with self.step(f"{label} text request"):
                first = self.text_request(page, label, TEXT_REQUEST, read_only)
                if read_only or bridge:
                    # a second request in the same iteration replaces the first (A-18); Enter applies it
                    self.text_request(page, label, TEXT_REQUEST_2, read_only, previous=first, shot="text2",
                                      via_enter=True)
                if bridge:
                    self.check_request_in_force(page, label, TEXT_REQUEST_2)
                    self.check_nothing_found(page, label)
                    self.check_undo_and_remove_request(page, label)

        shown = self.list_ids(page)
        with self.step(f"{label} get recommendations"):
            if clicks:
                self.c_requests += 1
            if self.apply(page):
                if offers:
                    self.note_slider_screen(page, label)
                self.shoot(page, f"{label}_it2")
                self.check_no_change_note(page, label, expected=False)
                self.check_list_is_new(page, label, shown)
                self.check_selection_step_back(page, label, clicks)
                if clicks:
                    self.check_marks_cleared(page, label)

        finished_early = False
        with self.step(f"{label} remaining iterations"):
            for it in range(MAX_ITERATIONS):
                if self.final_pending(page):
                    break
                self.like(page, 1)
                self.approve(page)
                shown |= self.list_ids(page)
                if self.args.early_finish == "all" and it == 0:
                    # round 2: "Finish with this list" instead of another round (with a change waiting, to be dropped)
                    self.finish_early(page, label, clicks, bridge)
                    finished_early = True
                    break
                if clicks:
                    self.c_requests += 1
                changed = False
                if bridge and it == 0:
                    self.check_requests_add_up(page, label)  # round 2: the same clause again, a new one: they add
                    changed = True
                elif bridge and it == 1:
                    self.check_remove_chip_and_reload(page, label)  # round 3: a chip's x, a reload mid-block
                    changed = True
                if not self.apply(page):
                    break
                if offers:
                    self.note_slider_screen(page, label)
                if bridge and it == 0:
                    self.check_chips_after_list(page, label, ["more: drama", "less: horror", "more: feel good"], ["x2"])
                # nothing was changed in this round (no slider, no new request, no mark): the note says so (K4)
                self.check_no_change_note(page, label, expected=not changed)
                self.check_list_is_new(page, label, shown)
                self.shoot(page, f"{label}_no_change" if not changed else f"{label}_it{it + 3}")

        with self.step(f"{label} complete"):
            if not finished_early:
                self.like(page, 1)
                self.approve(page)
            page.wait_for_selector("#steering-lock-message.visible")
            self.shoot(page, f"{label}_complete")
            link = page.locator(".lock-msg-btn:visible").first
            with page.expect_navigation(timeout=self.slow_ms):
                link.click()

    def like(self, page, n):
        for _ in range(n):
            cards = page.locator(".recommendations-scroll .rec-card:not(.selected)")
            if cards.count() == 0:
                self.issue("no unselected recommendation card to click")
                return
            card = cards.first
            try:
                card.click(timeout=5000)
            except PlaywrightTimeout:
                self.issue("card click was intercepted, dispatching the click instead")
                card.dispatch_event("click")

    def approve(self, page):
        if page.evaluate("() => typeof preferencesApproved !== 'undefined' && preferencesApproved"):
            return
        with page.expect_response(lambda r: "/approve-preferences" in r.url) as info:
            page.click("#approve-preferences-btn")
        if not info.value.ok:
            self.issue("approve-preferences failed", f"HTTP {info.value.status}")
        page.wait_for_function(
            """() => {
                const panel = document.getElementById('steering-panel');
                const lock = document.getElementById('steering-lock-message');
                return !panel?.classList.contains('locked') || lock?.classList.contains('visible');
            }"""
        )

    def final_pending(self, page):
        return page.evaluate(
            "() => { const b = document.getElementById('apply-btn');"
            " return !b || b.style.display === 'none'; }"
        )

    def apply(self, page):
        with page.expect_response(
            lambda r: "/adjust-features" in r.url, timeout=self.slow_ms
        ) as info:
            page.click("#apply-btn")
            # nothing changed in this round: the page asks first (its sentence, the button reads "Update anyway")
            # and updates on a second press, which it takes only after the sentence could be read (0.7 s)
            page.wait_for_timeout(250)
            if page.inner_text("#apply-btn").strip() == "Update anyway":
                if "You have not" not in page.inner_text("#foot-status"):
                    self.issue("Update anyway is offered without the sentence that says why",
                               page.inner_text("#foot-status"))
                page.wait_for_timeout(800)
                page.click("#apply-btn")
        data = safe_json(info.value)
        self.api(
            "adjust-features",
            info.value.status,
            {
                "status": data.get("status"),
                "message": data.get("message"),
                "iteration": data.get("iteration"),
                "is_final_iteration": data.get("is_final_iteration"),
                "n_recommendations": len(data.get("recommendations") or []),
            },
        )
        page.wait_for_selector("#loading-overlay.hidden", state="attached", timeout=self.slow_ms)
        self.settle(page)
        if data.get("status") != "success":
            self.issue("adjust-features did not succeed", str(data.get("message")))
            return False
        return True

    def suggestions(self, page, label):
        try:
            page.wait_for_selector("#text-suggestions .suggestion-chip", timeout=self.slow_ms)
        except PlaywrightTimeout:
            self.issue("no suggestion chips appeared (see the steering-suggestions response)")
            return
        chips = page.locator("#text-suggestions .suggestion-chip")
        rows = page.evaluate(
            """() => Array.from(document.querySelectorAll('#text-suggestions .suggestion-chip'))
                .map(c => ({ text: c.textContent, kind: c.className, title: c.title }))"""
        )
        self.api("steering-suggestions (DOM)", None, rows)
        chips.first.scroll_into_view_if_needed()
        self.shoot(page, f"{label}_it1_suggestions")
        chips.first.click()

    SLIDER_SCREEN_JS = """() => {
        const panel = document.getElementById('steering-panel');
        const ids = (sel, f) => Array.from(document.querySelectorAll(sel)).map(f);
        return { visible: !!panel && !panel.hidden,
                 grid: ids('#sliders-container .slider-card', el => el.id.replace('slider-card-', '')),
                 kept: ids('#prev-adjustments-body [data-remove-slider]', el => el.getAttribute('data-remove-slider')) };
    }"""

    def note_slider_screen(self, page, label):
        """The sliders on screen with the list just shown: the grid in DOM order and the sliders kept in Previous
        adjustments. The export's exposure records (sliders-shown) must say the same (check_event_export)."""
        screen = page.evaluate(self.SLIDER_SCREEN_JS)
        self.slider_screens.append(screen)
        self.api("slider screen", None, {"approach": label, "visible": screen["visible"], "grid": len(screen["grid"]),
                                         "kept": screen["kept"]})

    def search_concepts(self, page, label):
        """One concept search and back to the grid: the result cards on screen are the hits the export must list for it,
        in the same order (feature-search with origin "page"); no slider is moved from them."""
        if not page.locator("#feature-search-input").count():
            return
        page.fill("#feature-search-input", "war")
        page.click("#feature-search-btn")
        page.wait_for_timeout(300)
        cards = page.evaluate("() => Array.from(document.querySelectorAll('#feature-search-results .slider-card'))"
                              ".map(el => el.id.replace('search-slider-card-', ''))")
        self.searches.append({"query": "war", "cards": cards})
        self.api("concept search", None, {"approach": label, "query": "war", "cards": len(cards)})
        back = page.locator("#feature-search-back")
        if back.count() and back.is_visible():
            back.click()
        else:
            page.fill("#feature-search-input", "")
            page.click("#feature-search-btn")
        page.wait_for_timeout(200)

    def move_sliders(self, page, label):
        sliders = page.locator("#sliders-container input.slider-control")
        count = sliders.count()
        if count < 2:
            self.issue(f"expected two sliders, found {count}")
        moved = []
        for idx, (key, presses, raw) in enumerate((("ArrowRight", 12, 320), ("ArrowLeft", 8, 120))):
            if idx >= count:
                break
            slider = sliders.nth(idx)
            fid = slider.get_attribute("data-feature-id")
            slider.scroll_into_view_if_needed()
            slider.focus()
            for _ in range(presses):
                slider.press(key)
            value_box = page.locator(f'[id="slider-value-{fid}"]')
            value = value_box.inner_text().strip() if value_box.count() else ""
            if value in ("", "0", "0.00"):
                # Keyboard did not reach the range input; set it the way a drag would.
                slider.evaluate(
                    """(el, raw) => { el.value = String(raw);
                        el.dispatchEvent(new Event('input', { bubbles: true }));
                        el.dispatchEvent(new Event('change', { bubbles: true })); }""",
                    raw,
                )
                value = value_box.inner_text().strip() if value_box.count() else ""
                self.issue(f"slider {fid} did not move with the keyboard; set it directly")
            label_box = page.locator(f'[id="slider-card-{fid}"] .slider-label')
            name = label_box.inner_text().strip() if label_box.count() else ""
            moved.append({"feature_id": fid, "label": name, "value": value})
        self.api("sliders (DOM)", None, moved)
        self.shoot(page, f"{label}_it1_sliders")

    # ------------------------------------------------------- condition C (clicks)

    MARK_STATE_JS = """() => Array.from(document.querySelectorAll('.recommendations-scroll .rec-card')).map(c => ({
        id: c.dataset.movieId, selected: c.classList.contains('selected'),
        more: c.querySelector('.mark-more')?.getAttribute('aria-pressed') === 'true',
        less: c.querySelector('.mark-less')?.getAttribute('aria-pressed') === 'true',
        disabled: !!c.querySelector('.mark-btn')?.disabled }))"""

    def check_starting_list(self, page, label, clicks):
        """Round 1 (2026-12-01): the starting list has no selection step. No confirm button, the heading says it is the
        starting list, the panel is open from the start, a poster click selects nothing (C: the marks work)."""
        title = page.inner_text("#approval-title").strip()
        if "Starting list" not in title:
            self.issue("the first heading does not say it is the starting list", title)
        if page.locator("#approve-preferences-btn").is_visible():
            self.issue("round 1 shows the selection button")
        copy = page.inner_text("#approval-copy").strip() if page.locator("#approval-copy").is_visible() else ""
        if "controls below" not in copy:   # console (2026-12-02): the controls are under the list
            self.issue("round 1 does not say the controls below steer the list", copy)
        if page.evaluate("() => document.getElementById('steering-panel').classList.contains('locked')"):
            self.issue("the control panel is locked in round 1")
        if page.locator("#lock-hint").is_visible():
            self.issue("the 'confirm your selection' hint shows in round 1")
        if page.locator("#step2-label").is_visible():
            self.issue("the panel says Step 2 in round 1")
        if page.is_disabled("#apply-btn"):
            self.issue("Get Recommendations is disabled in round 1")
        card = page.locator(".recommendations-scroll .rec-card").first
        card.click()
        if page.locator(".recommendations-scroll .rec-card.selected").count():
            self.issue("a poster of the starting list can be selected")
        if clicks and page.locator(".mark-btn:disabled").count():
            self.issue("the marks are locked in round 1")
        self.api("starting list", None, {"title": title, "copy": copy})
        self.shoot(page, f"{label}_it1_starting_list")

    def finish_early(self, page, label, clicks, bridge):
        """Round 2, selection confirmed: 'Finish with this list' is offered next to Get Recommendations; a change that is
        waiting is dropped; the page asks once in itself (no dialog), 'Keep going' backs out, 'Yes, finish' ends the block
        with the list on screen as its final list (the lock message, no new list)."""
        button = page.locator("#finish-early-btn")
        if not button.is_visible() or button.is_disabled():
            self.issue("'Finish with this list' is not offered in round 2 after the selection is confirmed")
            return
        text = button.inner_text().strip()
        box = button.bounding_box() or {}
        apply_box = page.locator("#apply-btn").bounding_box() or {}
        # console (2026-12-02): zone C stacks the two buttons in one column (Get Recommendations, then Finish with this list below)
        if (not box or not apply_box or abs(box["x"] - apply_box["x"]) > 2 or abs(box["width"] - apply_box["width"]) > 2
                or not 0 < box["y"] - apply_box["y"] <= 64 or box["height"] > 48):
            self.issue("the finish button is not under Get Recommendations in the same column", f"{box} vs {apply_box}")
        self.shoot(page, f"{label}_it2_finish_offered")
        # a change that waits (dropped by the finish)
        if clicks:
            self.mark(page, 3, 1)
        elif bridge:
            self.text_request(page, label, "more comedy", False, shot="finish_pending", via_enter=True)
        else:
            slider = page.locator("#sliders-container input.slider-control").first
            slider.scroll_into_view_if_needed()
            slider.focus()
            for _ in range(4):
                slider.press("ArrowRight")
        waiting = page.inner_text("#control-state").strip()
        if "wait" not in waiting:
            self.issue("a change is waiting but the footer does not say so", waiting)
        before = self.list_ids(page)
        dialogs_before = len(self.log["dialogs"])   # the walk's own handler records any native dialog (and fails the walk)
        button.click()
        page.wait_for_selector("#finish-confirm:not([hidden])", timeout=5000)
        if page.locator("#apply-btn").is_visible() or page.locator("#finish-yes-btn").inner_text().strip() != "Yes, finish":
            self.issue("the in-page confirmation does not replace the buttons")
        self.shoot(page, f"{label}_it2_finish_confirm")
        page.click("#finish-no-btn")
        if page.locator("#finish-confirm").is_visible() or not page.locator("#apply-btn").is_visible():
            self.issue("'Keep going' did not bring the buttons back")
        button.click()
        with page.expect_response(lambda r: "/finish-block-early" in r.url, timeout=self.slow_ms) as info:
            page.click("#finish-yes-btn")
        data = safe_json(info.value)
        self.api("finish-block-early", info.value.status, {"label": text, "response": data})
        if data.get("status") != "ok" or data.get("round") != 2 or data.get("pending_changes") is not True:
            self.issue("finish-block-early did not answer as expected", json.dumps(data))
        if len(self.log["dialogs"]) != dialogs_before:
            self.issue("a browser dialog was used for the confirmation", str(self.log["dialogs"][dialogs_before:]))
        page.wait_for_selector("#steering-lock-message.visible", timeout=self.slow_ms)
        badge = page.inner_text("#iteration-badge").strip()
        if badge != "Final list":
            self.issue("the badge does not say Final list after the finish", badge)
        if self.list_ids(page) != before:
            self.issue("the list on screen changed at the finish")
        if page.locator("#apply-btn").is_visible() or page.locator("#finish-early-btn").is_visible():
            self.issue("the request buttons are still shown after the finish")
        if bridge and page.input_value("#text-input"):
            self.issue("the dropped request is still in the box")
        self.early_finishes += 1
        self.shoot(page, f"{label}_it2_finished_early")

    def check_selection_step_back(self, page, label, clicks):
        """From round 2 on step 1 (select, confirm) comes first and the panel waits for the confirmation."""
        title = page.inner_text("#approval-title").strip()
        if "Step 1" not in title:
            self.issue("round 2 does not show step 1", title)
        if not page.locator("#approve-preferences-btn").is_visible():
            self.issue("round 2 does not show the selection button")
        if not page.evaluate("() => document.getElementById('steering-panel').classList.contains('locked')"):
            self.issue("the panel is open in round 2 before the selection is confirmed")
        if not page.locator("#step2-label").is_visible():
            self.issue("the panel does not say Step 2 in round 2")
        if page.locator("#finish-early-btn").is_visible():
            self.issue("'Finish with this list' is offered before the selection is confirmed")
        if clicks:
            self.check_marks_locked(page, label)

    def check_marks_locked(self, page, label):
        state = page.evaluate(self.MARK_STATE_JS)
        if not state or any(not c["disabled"] for c in state):
            self.issue("the mark buttons are usable before the selection is confirmed")
        if any(c["more"] or c["less"] for c in state):
            self.issue("a card is marked before any mark")

    def check_click_surface(self, page, label):
        """C: instructions about the marks, the bars, no slider, no text box, no search; two buttons on every card."""
        text = page.inner_text(".steering-instructions")
        if "More like this" not in text or "bars" not in text.lower():
            self.issue("the click instructions do not name the marks and the bars", text[:160])
        for sel in ("#sliders-container", "#text-input", "#feature-search-input"):
            if page.locator(sel).count():
                self.issue(f"the click block shows {sel}")
        cards = page.locator(".recommendations-scroll .rec-card").count()
        if page.locator(".recommendations-scroll .rec-card .mark-more").count() != cards or cards == 0:
            self.issue("not every card has the two mark buttons")
        if page.locator(".mark-btn:disabled").count():
            self.issue("mark buttons stay disabled after the selection was confirmed")

    def mark(self, page, index, which):
        """Click the "more" (which=1) or "less" (-1) button of the index-th card and wait for the server's bars."""
        button = page.locator(".recommendations-scroll .rec-card").nth(index).locator(
            ".mark-more" if which == 1 else ".mark-less")
        with page.expect_response(lambda r: "/example-mark" in r.url, timeout=self.slow_ms) as info:
            button.click()
        self.example_marks += 1
        data = safe_json(info.value)
        if data.get("status") != "ok":
            self.issue("example-mark failed", str(data.get("message")))
        page.wait_for_timeout(200)
        return data

    def mark_movies(self, page, label):
        before = {c["id"]: c["selected"] for c in page.evaluate(self.MARK_STATE_JS)}
        # two cards not selected: a mark must not select them
        free = [i for i, c in enumerate(page.evaluate(self.MARK_STATE_JS)) if not c["selected"]][:4]
        if len(free) < 4:
            self.issue("not enough unselected cards to mark")
            return
        self.mark(page, free[0], 1)
        self.mark(page, free[1], 1)
        data = self.mark(page, free[2], -1)
        state = page.evaluate(self.MARK_STATE_JS)
        marked = [(c["id"], c["more"], c["less"]) for c in state if c["more"] or c["less"]]
        if len(marked) != 3:
            self.issue("three marks were clicked, %d cards show a mark" % len(marked))
        if any(c["selected"] != before.get(c["id"]) for c in state):
            self.issue("a mark changed the selection (they must be separate)")
        rows = page.evaluate("""() => Array.from(document.querySelectorAll('#example-bars .text-bridge-row'))
            .map(r => ({label: r.querySelector('.text-bridge-label')?.textContent.trim(),
                        neg: !!r.querySelector('.text-bridge-bar.neg')}))""")
        shown = data.get("shown") or []
        if not rows or len(rows) != len(shown):
            self.issue(f"{len(shown)} concepts returned for the marks but {len(rows)} bars drawn")
        for r, a in zip(rows, shown):
            if r["label"] != str(a.get("label")) or r["neg"] != (float(a.get("coef", 0)) < 0):
                self.issue(f"bar {r} differs from the server's {a}")
        count = page.inner_text("#example-marks-count").strip()
        if "2 “more like this”, 1 “less like this”" not in count:
            self.issue("the mark count line is wrong", count)
        self.api("marks", None, {"marked": marked, "bars": rows, "count": count})
        self.shoot(page, f"{label}_it1_marks")
        # the same button again removes the mark; undo brings it back
        self.mark(page, free[1], 1)
        if len([c for c in page.evaluate(self.MARK_STATE_JS) if c["more"] or c["less"]]) != 2:
            self.issue("a second click on the same mark button did not remove the mark")
        with page.expect_response(lambda r: "/example-mark" in r.url, timeout=self.slow_ms):
            page.click("#undo-btn")
        self.example_marks += 1
        page.wait_for_timeout(200)
        if len([c for c in page.evaluate(self.MARK_STATE_JS) if c["more"] or c["less"]]) != 3:
            self.issue("undo did not bring the removed mark back")
        self.shoot(page, f"{label}_it1_undo_mark")

    def check_marks_cleared(self, page, label):
        state = page.evaluate(self.MARK_STATE_JS)
        if any(c["more"] or c["less"] for c in state):
            self.issue("the new list starts with marks (the marks are per round)")
        if page.locator("#example-bars .text-bridge-row").count() == 0:
            self.issue("the bars of what acts disappeared after Get Recommendations")

    # ------------------------------------------------------- every condition

    def list_ids(self, page):
        return set(page.evaluate("""() => Array.from(document.querySelectorAll('.recommendations-scroll .rec-card'))
            .map(c => c.dataset.movieId)"""))

    def check_list_is_new(self, page, label, shown_before):
        now = self.list_ids(page)
        again = now & set(shown_before)
        if again:
            self.issue("a new list repeats %d movie(s) already shown in the block" % len(again), ",".join(sorted(again)[:5]))

    def check_no_change_note(self, page, label, expected):
        box = page.locator("#no-change-note")
        visible = box.count() > 0 and box.is_visible()
        text = box.inner_text().strip() if visible else ""
        if expected:
            self.no_change_lists += 1
            if not visible or NO_CHANGE_TEXT not in text:
                self.issue("a round without change does not say why the list changed little", text)
        elif visible:
            self.issue("the no-change note shows after a round that changed something", text)
        self.api("no-change note", None, {"expected": expected, "shown": visible, "text": text})

    def check_mode_surface(self, page, label, has_text, read_only, bridge=False):
        """The step instructions and controls match the mode (A-37, A-8; the text bridge: bars, no sliders)."""
        with self.step(f"{label} mode surface"):
            text = page.inner_text(".steering-instructions").lower()
            has_search = page.locator("#feature-search-input").count() > 0
            if bridge:
                if "slider" in text or "double-click" in text or "search" in text:
                    self.issue("text-bridge instructions mention sliders, double-click or search", text[:160])
                if "bars" not in text:
                    self.issue("text-bridge instructions do not say what the bars show", text[:160])
                if has_search:
                    self.issue("the text-bridge block shows the concept search")
                if page.locator("#text-steering-example").count() != 1:
                    self.issue("the static example line is missing")
                else:  # the three example requests follow the study option text_examples (Q2, default on)
                    line = page.inner_text("#text-steering-example").strip()
                    if self.text_examples and "Examples:" not in line:
                        self.issue("the example requests are missing (text_examples is on)", line)
                    if not self.text_examples and ("Examples:" in line or "Press Enter to apply." not in line):
                        self.issue("the example line does not follow text_examples: false", line)
            elif read_only:
                if "double-click" in text or "search" in text:
                    self.issue("text-only instructions mention double-click or search", text[:120])
                if has_search:
                    self.issue("text-only mode shows the concept search")
                note = page.inner_text("#slider-readonly-note").strip()
                if "rephrase" not in note.lower():
                    self.issue("read-only note is missing", note)
            elif "double-click" not in text and page.locator("#sliders-container").count():
                self.issue("slider instructions do not mention double-click", text[:120])
            if not read_only and page.locator("#sliders-container").count() and not has_search:
                self.issue("the concept search is missing next to the sliders")

    def check_shared_features(self, page, label):
        """The same in both conditions: goal reminder, undo, reset (app session 2026-11-19)."""
        found = {sel: page.locator(sel).count() for sel in ("#goal-reminder", "#undo-btn", "#reset-all-btn")}
        self.api("shared features", None, found)
        for sel, n in found.items():
            want = 1 if self.require_goal or sel != "#goal-reminder" else 0  # no goal asked: no reminder line
            if n != want:
                self.issue(f"{sel} is shown {n} times on the {label} page, expected {want}")
        if page.locator("#undo-btn").count() and not page.locator("#undo-btn").is_disabled():
            self.issue("undo is enabled before any change")

    def check_undo_slider(self, page, label):
        """Undo returns the last moved slider to its value before the move."""
        moved = page.evaluate("() => controlHistory.length ? controlHistory[controlHistory.length - 1] : null")
        if not moved:
            self.issue("a slider move left nothing to undo")
            return
        n = page.evaluate("() => controlHistory.length")
        page.click("#undo-btn")
        page.wait_for_function("(n) => controlHistory.length < n", arg=n)
        now = page.evaluate("(fid) => featureAdjustments[fid]", moved["id"])
        if abs(float(now or 0) - float(moved["before"])) > 1e-9:
            self.issue(f"undo left slider {moved['id']} at {now}, expected {moved['before']}")
        self.api("undo slider", None, {"change": moved, "after_undo": now})
        self.shoot(page, f"{label}_it1_undo")

    def chips(self, page):
        """The clause chips of the text box ("more: drama", "x2" included), in order."""
        return page.evaluate(r"""() => Array.from(document.querySelectorAll('#text-requests-list .text-request-chip'))
            .map(c => c.textContent.replace(/\u00d7/g, '').replace(/\s+/g, ' ').trim())""")

    def check_request_in_force(self, page, label, expected):
        """The chips are the clauses of the latest apply (this round's draft replaces the earlier draft)."""
        chips = self.chips(page)
        words = [w for w in re.findall(r"[a-z]+", expected.lower()) if w not in ("a", "bit", "more", "less", "no", "at", "all")]
        if not words or not all(any(w in c for c in chips) for w in words):
            self.issue("the request in force is not the latest request", f"{chips!r} vs {expected!r}")
        self.api("request in force", None, {"shown": chips})

    def check_requests_add_up(self, page, label):
        """Round 2: asking for a clause again adds a step (x2), a new clause is appended, the earlier ones keep acting;
        applying again in the same round replaces the draft only."""
        before = self.chips(page)
        if before != ["more: drama", "less: horror"]:
            self.issue("the chips after round 1 are not the clauses of its request", repr(before))
        self.text_request(page, label, "more drama, more feel-good", False, shot="add1", via_enter=True)
        self.text_request(page, label, "more drama, more feel-good, less horror", False, shot="add2", via_enter=True)
        # "less horror" cancels nothing here (the clause is "less horror", the same sign): it makes x2
        got = self.chips(page)
        if got != ["more: drama x2", "less: horror x2", "more: feel good"]:
            self.issue("the requests did not add up", repr(got))
        self.text_request(page, label, "more drama, more feel-good", False, shot="add3", via_enter=True)  # replaces the draft
        got = self.chips(page)
        if got != ["more: drama x2", "less: horror", "more: feel good"]:
            self.issue("applying again in the same round did not replace the draft", repr(got))
        bars = page.locator("#detected-tags-container .text-bridge-row").count()
        self.api("requests add up", None, {"chips": got, "bars": bars})
        pending = page.inner_text("#control-state").strip()
        if "wait" not in pending:
            self.issue("the footer does not say that changes wait", pending)
        self.shoot(page, f"{label}_it2_requests_add_up")

    def check_chips_after_list(self, page, label, expected, counts):
        got = self.chips(page)
        for e in expected:
            if not any(c.startswith(e) for c in got):
                self.issue("a clause chip is missing after the list", f"{e!r} not in {got!r}")
        basis = page.inner_text("#list-basis").strip() if page.locator("#list-basis").is_visible() else ""
        if "drama" not in basis:
            self.issue("the line above the list does not name the active requests", basis)
        self.api("chips after list", None, {"chips": got, "basis": basis})

    def check_remove_chip_and_reload(self, page, label):
        """Round 3: a chip's x is a change that waits for Get Recommendations; a new request is one more; a reload keeps
        the chips, the draft and the bars (restored from the server)."""
        before = self.chips(page)
        with page.expect_response(lambda r: "/remove-text-clause" in r.url, timeout=self.slow_ms):
            page.click("#text-requests-list .text-request-chip:has-text('feel good') .text-request-remove")
        self.clause_removals += 1
        page.wait_for_function("() => !Array.from(document.querySelectorAll('#text-requests-list .text-request-chip')).some(c => c.textContent.includes('feel good'))")
        after = self.chips(page)
        if len(after) != len(before) - 1:
            self.issue("the x did not remove one clause", f"{before!r} -> {after!r}")
        state = page.inner_text("#control-state").strip()
        if "1 change waits" not in state:
            self.issue("a removed chip is not counted as a change waiting", state)
        self.text_request(page, label, "less drama", False, shot="add4", via_enter=True)  # draft cancels one step of drama
        chips = self.chips(page)
        bars = page.evaluate("() => document.querySelector('#detected-tags-container')?.innerHTML || ''")
        page.reload()
        page.wait_for_selector(".rec-card", timeout=self.slow_ms)
        self.settle(page)
        again = self.chips(page)
        box = page.input_value("#text-input")
        bars_again = page.evaluate("() => document.querySelector('#detected-tags-container')?.innerHTML || ''")
        if again != chips:
            self.issue("a reload did not restore the chips", f"{chips!r} -> {again!r}")
        if box != "less drama":
            self.issue("a reload did not restore the draft in the box", repr(box))
        if bars.count("text-bridge-row") != bars_again.count("text-bridge-row") or not bars_again:
            self.issue("a reload did not restore the bars")
        self.api("remove and reload", None, {"before": before, "after": after, "chips": chips, "restored": again})
        self.shoot(page, f"{label}_it3_reloaded")
        if not page.evaluate("() => typeof preferencesApproved !== 'undefined' && preferencesApproved"):
            self.approve(page)

    def check_nothing_found(self, page, label):
        """A request with no clause says so and changes nothing."""
        before = page.inner_text("#text-requests-list").strip()
        page.fill("#text-input", "please")
        with page.expect_response(lambda r: "/parse-text-steering" in r.url, timeout=self.slow_ms) as info:
            page.press("#text-input", "Enter")
        self.text_requests += 1
        data = safe_json(info.value)
        page.wait_for_function("() => document.getElementById('text-steering-no-match')?.style.display === ''")
        message = page.inner_text("#text-steering-no-match").strip()
        after = page.inner_text("#text-requests-list").strip()
        if data.get("status") != "no-match" or "Nothing found" not in message:
            self.issue("a request with no clause did not say 'Nothing found'", message)
        if after != before:
            self.issue("a request that found nothing changed the request in force", f"{before!r} -> {after!r}")
        self.api("nothing found", None, {"message": message, "in_force": after})
        self.shoot(page, f"{label}_it1_nothing_found")

    def check_undo_and_remove_request(self, page, label):
        """Undo brings back the previous draft; each chip's x removes its clause (its own event); then the latest request
        is applied again."""
        with page.expect_response(lambda r: "/parse-text-steering" in r.url, timeout=self.slow_ms):
            page.click("#undo-btn")
        self.text_requests += 1
        self.check_request_in_force(page, label, TEXT_REQUEST)
        while page.locator("#text-requests-list .text-request-remove").count():
            with page.expect_response(lambda r: "/remove-text-clause" in r.url, timeout=self.slow_ms):
                page.click("#text-requests-list .text-request-remove >> nth=0")
            self.clause_removals += 1
            page.wait_for_timeout(100)
        if page.locator("#text-requests").is_visible():
            self.issue("the request is still shown after every x")
        self.shoot(page, f"{label}_it1_request_removed")
        self.text_request(page, label, TEXT_REQUEST_2, False, shot="text3", via_enter=True)
        self.check_request_in_force(page, label, TEXT_REQUEST_2)

    def check_read_only_sliders(self, page, label):
        """Every slider of the text-only block is disabled and styled read-only."""
        sliders = page.locator("#sliders-container input.slider-control")
        count = sliders.count()
        enabled = page.locator("#sliders-container input.slider-control:not([disabled])").count()
        if count < 2:
            self.issue(f"expected the read-only slider grid, found {count} sliders")
        if enabled:
            self.issue(f"{enabled} slider(s) of the text-only block can be moved")
        first = sliders.first
        before = first.input_value()
        first.evaluate("el => el.dispatchEvent(new Event('input', { bubbles: true }))")
        if first.input_value() != before:
            self.issue("a read-only slider changed")
        self.api("read-only sliders", None, {"sliders": count, "enabled": enabled})
        self.shoot(page, f"{label}_it1_readonly_sliders")

    SLIDER_STATE_JS = r"""() => {
        const rows = [];
        for (const [fid, v] of Object.entries(featureAdjustments)) {
            if (Math.abs(v) < 0.001) continue;
            const box = document.getElementById('slider-value-' + fid);
            const input = document.getElementById('slider-' + fid);
            rows.push({
                fid, acting: v, expected: formatAdjustmentValue(v),
                shown: box ? box.textContent.trim() : null,
                slider: input ? parseFloat(input.value) : null,
                disabled: input ? input.disabled : null,
            });
        }
        const shownNotActing = Array.from(document.querySelectorAll('.slider-value'))
            .map(el => ({ fid: el.id.replace('slider-value-', ''), text: el.textContent.trim() }))
            .filter(x => !/^[+-]?0(\.00)?$/.test(x.text) && Math.abs(featureAdjustments[x.fid] || 0) < 0.001);
        return { rows, shownNotActing };
    }"""

    def check_sliders_match_text(self, page, label, data, read_only, previous):
        """Read-only sliders show exactly the values that act, which are the parsed text values."""
        state = page.evaluate(self.SLIDER_STATE_JS)
        server = {str(k): float(v) for k, v in (data.get("adjustments") or {}).items() if abs(float(v)) > 0.001}
        for fid, v in server.items():
            if abs(round(v * 20) / 20 - v) > 1e-9:
                self.issue(f"text value {fid}={v} is not on the 0.05 slider grid")
        acting = {r["fid"]: r["acting"] for r in state["rows"]}
        if read_only:
            if set(acting) != set(server):
                self.issue("sliders that act differ from the parsed text", f"acting={sorted(acting)} text={sorted(server)}")
            for fid, v in server.items():
                if abs(acting.get(fid, 0) - v) > 1e-9:
                    self.issue(f"slider {fid} acts with {acting.get(fid)} but the text set {v}")
            for row in state["rows"]:
                if row["shown"] != row["expected"]:
                    self.issue(f"slider {row['fid']} shows {row['shown']}, acting {row['expected']}")
                if row["slider"] is not None and abs(row["slider"] - (200 + row["acting"] * 200)) > 1:
                    self.issue(f"slider {row['fid']} knob is not at the acting value")
                if row["disabled"] is False:
                    self.issue(f"slider {row['fid']} is not read-only")
            if state["shownNotActing"]:
                self.issue("sliders show a value that does not act", json.dumps(state["shownNotActing"]))
            if previous:
                gone = [f for f in previous if f not in server and f in acting]
                if gone:
                    self.issue("the second text request did not replace the first", ",".join(gone))
        self.api("sliders vs text", None, {"text_values": server, "acting": acting,
                                           "read_only": read_only, "replaced": bool(previous)})
        return server

    def text_request(self, page, label, request_text=None, read_only=False, previous=None, shot="text_evidence",
                     via_enter=False):
        request_text = request_text or TEXT_REQUEST
        self.text_requests += 1
        page.fill("#text-input", request_text)
        with page.expect_response(
            lambda r: "/parse-text-steering" in r.url, timeout=self.slow_ms
        ) as info:
            if via_enter:
                page.press("#text-input", "Enter")
            else:
                page.click("#parse-text-btn")
        data = safe_json(info.value)
        self.api(
            "parse-text-steering",
            info.value.status,
            {
                "query": request_text,
                "status": data.get("status"),
                "message": data.get("message"),
                "features": [
                    {k: f.get(k) for k in ("id", "label", "weight", "phrase")}
                    for f in data.get("features") or []
                ],
                "segments": [
                    {
                        "text": s.get("text"),
                        "direction": s.get("direction"),
                        "words": [w.get("term") for w in s.get("words") or []],
                        "evidence": [m.get("title") for m in s.get("evidence") or []],
                    }
                    for s in data.get("segments") or []
                ],
            },
        )
        page.wait_for_function(
            """() => document.querySelector('#detected-tags-container')?.children.length
                || document.getElementById('text-steering-no-match')?.style.display === ''"""
        )
        page.locator("#detected-tags-container").scroll_into_view_if_needed()
        server = self.check_sliders_match_text(page, label, data, read_only, previous)
        if data.get("text_bridge_shown") is not None:
            self.check_text_bridge_bars(page, label, data, server)
        self.shoot(page, f"{label}_it1_{shot}")
        return server

    def check_text_bridge_bars(self, page, label, data, server):
        """Text bridge (thesis A11): the concepts the sentence moved are read-only signed bars; no slider is set."""
        shown = data.get("text_bridge_shown") or []
        rows = page.evaluate("""() => Array.from(document.querySelectorAll('#detected-tags-container .text-bridge-row'))
            .map(r => ({label: r.querySelector('.text-bridge-label')?.textContent.trim(),
                        neg: !!r.querySelector('.text-bridge-bar.neg')}))""")
        if server:
            self.issue("the text bridge set slider values", json.dumps(server))
        if len(rows) != len(shown):
            self.issue(f"{len(shown)} text-bridge atoms returned but {len(rows)} bars drawn")
        for r, a in zip(rows, shown):
            if r["label"] != str(a.get("label")):
                self.issue(f"bar shows {r['label']!r}, the server returned {a.get('label')!r}")
            if r["neg"] != (float(a.get("coef", 0)) < 0):
                self.issue(f"bar sign of {r['label']!r} differs from the coefficient {a.get('coef')}")
        self.api("text bridge bars", None, {"shown": shown, "drawn": rows})

    # ---------------------------------------------------------- questionnaire

    def questionnaire(self, page, last_label):
        query = parse_qs(urlparse(page.url).query)
        final = "_complete-study" in (query.get("continuation_url") or [""])[0]
        label = "final_questionnaire" if final else f"{last_label}_questionnaire"
        with self.step(label):
            page.wait_for_selector("#questionnaireForm")
            self.settle(page)
            # One set of shots per questionnaire file: the approaches share a template.
            qfile = (query.get("questionnaire_file") or [label])[0]
            if qfile not in self.seen_questionnaires:
                self.seen_questionnaires.add(qfile)
                self.shoot(page, label)
            if final:
                self.final_page(page)
            else:
                self.block_questionnaire(page, last_label)
            filled = page.evaluate(FILL_QUESTIONNAIRE_JS)
            self.api("questionnaire fill", None, {"file": qfile, "filled": filled})
            invalid = page.evaluate(
                """() => Array.from(document.querySelectorAll('#questionnaireForm :invalid'))
                    .map(el => el.name || el.id).filter(Boolean)"""
            )
            if invalid:
                fields = ", ".join(sorted(set(invalid)))
                self.issue("questionnaire still has invalid fields", fields)
                return
            with page.expect_navigation(timeout=self.slow_ms):
                page.click("#questionnaireSubmit")

    def block_questionnaire(self, page, last_label):
        """The after-block questionnaire names the block neutrally; with a goal asked it shows it again (G1)."""
        if page.locator('input[name="e1_easy_to_use"]').count() == 0:
            return  # another questionnaire file (e.g. the slider study's)
        if not self.require_goal and (page.locator('input[name="g1_goal_met"]').count()
                                      or page.locator("#goal-reminder-text").count()):
            self.issue("the block questionnaire shows the goal item although no goal is asked")
        heading = page.inner_text(".questionnaire-title").strip()
        if self.approach_naming == "names":
            if ("the " + self.shown(self.current_label)) not in heading:
                self.issue("the block questionnaire does not name the approach just used", heading)
        elif self.neutral_expected and not re.search(r"Approach [A-Z]\b", heading):
            self.issue("the block questionnaire does not show the neutral label", heading)
        shown = page.inner_text("#goal-reminder-text").strip() if page.locator("#goal-reminder-text").count() else ""
        if self.require_goal and shown != GOAL_TEXT:
            self.issue("G1 does not show the goal typed before the block", shown)
        fields = ["e1_easy_to_use", "e2_quick_understanding", "e3_capabilities", "x1_concepts_clear"]
        for field in fields + (["g1_goal_met"] if self.require_goal else []):
            if page.locator(f'input[name="{field}"]').count() != 7:
                self.issue(f"{field} is not a 7-point item")
        self.api("block questionnaire", None, {"label": last_label, "goal_shown": shown})

    def final_page(self, page):
        """Recall aid, forced choices without 'same' (two approaches) or rankings without ties (three), the rest."""
        blocks = page.locator("#recall-aid .recall-block").count()
        if blocks != self.n_models:
            self.issue("recall aid does not show every block", "%d of %d" % (blocks, self.n_models))
        recall_text = page.inner_text("#recall-aid") if blocks else ""
        for heading in self.label_to_condition:
            if self.shown(heading) not in recall_text:
                self.issue(f"recall aid does not name {self.shown(heading)}")
        if self.require_goal and recall_text.count(GOAL_TEXT) != blocks:
            self.issue("recall aid does not show each block's goal")
        if not self.require_goal and "Your goal" in recall_text:
            self.issue("recall aid shows a goal although no goal is asked")
        if self.recall_steering_line:  # Q3: each block says how it was steered, from its own condition
            found = page.evaluate("""() => Array.from(document.querySelectorAll('#recall-aid .recall-block')).map(b => [
                b.dataset.label || (b.querySelector('.card-title')?.textContent || '').replace('Approach ', '').trim(),
                (b.querySelector('.recall-steered')?.textContent || '').trim()])""")
            for letter, line in found:
                sig = self.id_to_sig.get(self.label_to_condition.get(letter, ""), "")
                want = RECALL_LINES.get(sig, "")
                if not want or line != want:
                    self.issue(f"recall aid line of {self.shown(letter)} is {line!r}, expected {want!r} ({sig})")
            self.api("recall steering lines", None, {"found": found})
        if page.locator("#ranking").count():
            self.rank_approaches(page)
        else:
            for field, choice in FORCED_CHOICES.items():
                values = page.eval_on_selector_all(
                    f'input[name="{field}"]', "els => els.map(e => e.value)"
                )
                if sorted(values) != ["A", "B"]:
                    self.issue(f"{field} is not a forced A/B choice", str(values))
                page.click(f'label:has(input[name="{field}"][value="{choice}"])')
        page.click('label:has(input[name="know_author"][value="no"])')
        page.fill("#h_purpose_text", "QA walkthrough: comparing two interfaces")
        page.select_option("#demo_age_band", "25-34")
        page.select_option("#demo_field", "cs_it")
        page.click('label:has(input[name="demo_movie_familiarity"][value="4"])')
        self.api("final page", None, {"recall_blocks": blocks,
                                      "choices": RANK_CHOICES if page.locator("#ranking").count() else FORCED_CHOICES})

    def rank_approaches(self, page):
        """Rows in the fixed order A, B, C (not the block order), a tie cleared by the page, then RANK_CHOICES."""
        rows = page.evaluate("""() => Array.from(document.querySelector('#ranking .ranking-question')
            .querySelectorAll('th[scope=row]')).map(e => e.textContent.trim())""")
        fixed = [self.shown(lab) for lab in sorted(self.label_to_condition)]
        if rows != fixed:
            self.issue("the ranking rows are not in the fixed order A, B, C", "%s vs %s" % (rows, fixed))
        cell = lambda field, label, place: page.locator(  # noqa: E731
            f'label.ranking-cell:has(input[name="{field}_{label}"][value="{place}"])')
        first = list(RANK_CHOICES["r1_preference"])
        cell("r1_preference", first[0], 1).click()
        cell("r1_preference", first[1], 1).click()  # a tie: the page must clear the first one
        cleared = page.evaluate(f"() => !document.querySelector('input[name=\"r1_preference_{first[0]}\"]:checked')")
        if not cleared:
            self.issue("the ranking page kept two approaches in the same place")
        self.shoot(page, "final_ranking_tie_cleared")
        for field, order in RANK_CHOICES.items():
            for place, label in enumerate(order, start=1):
                cell(field, label, place).click()
        self.shoot(page, "final_ranking")

    # ------------------------------------------------------------- event log

    def check_events(self, browser, join_url):
        """Download the anonymised export of the study and assert the per-type counts."""
        from check_event_export import check_export

        guid = (parse_qs(urlparse(join_url).query).get("guid") or [""])[0]
        email = os.environ.get("QA_ADMIN_EMAIL", "")
        password = os.environ.get("QA_ADMIN_PASSWORD", "")
        context = self.new_context(browser)
        page = context.new_page()
        try:
            with self.step("event export check"):
                if not self.login(page, email, password):
                    self.issue("admin login failed for the export check")
                    return
                time.sleep(3)  # the last browser events are flushed on page hide
                resp = self.request(page).get(self.url("/eventlog/admin/export/%s" % guid))
                if not resp.ok:
                    self.issue("export download failed", str(resp.status))
                    return
                # the anonymised export next to the shots (for qa/compare_event_exports.py; the folder is git-ignored)
                (self.out / "event_export.zip").write_bytes(resp.body())
                n_models = len(json.loads(Path(self.args.config).read_text(encoding="utf-8")).get("models") or [1])
                conf = json.loads(Path(self.args.config).read_text(encoding="utf-8"))
                full_walk = not self.args.approaches
                final_expected = full_walk and conf.get("questionnaire_file")
                counts, problems = check_export(
                    resp.body(),
                    approaches=self.args.approaches or n_models,
                    iterations=int(conf.get("num_iterations") or 3),
                    goals=self.require_goal,
                    text_requests=self.text_requests,
                    text_clause_removals=self.clause_removals,
                    forced_choices=(
                        {"choices": FORCED_CHOICES, "label_to_condition": self.label_to_condition}
                        if final_expected and n_models == 2 else None
                    ),
                    ranks=(
                        {"choices": RANK_CHOICES, "label_to_condition": self.label_to_condition}
                        if final_expected and n_models > 2 else None
                    ),
                    example_marks=self.example_marks,
                    c_requests=self.c_requests,
                    no_change_lists=self.no_change_lists,
                    early_finishes=self.early_finishes,
                    max_rounds_run=2 if self.early_finishes else None,
                    feature_trace=conf.get("slider_pool") in ("intervention_aware", "intervention_aware_all"),
                    exposure=True,
                    slider_screens=self.slider_screens,
                    searches=self.searches,
                )
                self.log["event_counts"] = counts
                print("[qa] event counts: %s" % dict(counts), flush=True)
                for problem in problems:
                    self.issue("event export", problem)
                if not problems:
                    print("[qa] event export check: OK", flush=True)
        finally:
            context.close()

    # -------------------------------------------------------------------- run

    def load_names(self):
        try:
            conf = json.loads(Path(self.args.config).read_text(encoding="utf-8"))
        except Exception:
            return
        models = conf.get("models") or []
        self.neutral_expected = len(models) > 1 and bool(conf.get("randomize_approach_order", True))
        self.approach_naming = "names" if str(conf.get("approach_naming") or "").strip().lower() == "names" else "letters"
        self.n_models = max(1, len(models))
        self.require_goal = bool(conf.get("require_goal"))
        self.recall_steering_line = bool(conf.get("recall_steering_line"))
        self.text_examples = conf.get("text_examples", True) is not False
        sigs = {}
        for idx, model in enumerate(models):
            name = model.get("name") or f"Approach {chr(65 + idx)}"
            self.name_to_id[name] = slug(model.get("id") or name)
            self.id_to_name[slug(model.get("id") or name)] = name
            mods = set(model.get("enabled_modalities") or [])
            sig = ("hybrid" if {"sliders", "text"} <= mods else "text" if "text" in mods
                   else "examples" if "examples" in mods else "sliders")
            sigs.setdefault(sig, []).append(slug(model.get("id") or name))
            self.id_to_sig[slug(model.get("id") or name)] = sig
        # a signature only identifies a condition when exactly one approach has it
        self.sig_to_id = {sig: ids[0] for sig, ids in sigs.items() if len(ids) == 1}

    def wait_for_server(self):
        if self.inproc:
            return True
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.url("/healthz"), timeout=5) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                time.sleep(2)
        return False

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for old in list(self.out.glob("*.png")) + [self.out / "console.json"]:
            if old.exists():
                old.unlink()
        self.load_names()
        if self.args.inprocess:
            self.start_inprocess()

        if not self.wait_for_server():
            self.issue("server not reachable", self.url("/healthz"))
            return self.save_log()

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=not self.args.headed, slow_mo=self.args.slow_mo
                )
                try:
                    join_url = self.args.join_url
                    if not join_url:
                        if os.environ.get("QA_ADMIN_EMAIL") and os.environ.get(
                            "QA_ADMIN_PASSWORD"
                        ):
                            join_url = self.create_study(browser)
                        else:
                            self.issue(
                                "no study to join",
                                "pass --join-url or set QA_ADMIN_EMAIL and QA_ADMIN_PASSWORD",
                            )
                    self.log["join_url"] = join_url
                    if join_url:
                        self.participate(browser, join_url)
                        if self.args.check_events:
                            self.check_events(browser, join_url)
                finally:
                    browser.close()
        except Exception as exc:
            self.issue("walkthrough aborted", short(exc))
        finally:
            if self.inproc and self.log.get("join_url"):  # the throwaway study's questionnaire copy (server/cache)
                import shutil

                guid = (parse_qs(urlparse(self.log["join_url"]).query).get("guid") or [""])[0]
                root = (QA_DIR.parent / "server" / "cache" / "sae_steering").resolve()
                cache = (root / guid).resolve()
                if guid and cache.parent == root and cache.is_dir():
                    shutil.rmtree(cache)
            # Keep what was collected even on Ctrl-C.
            path = self.save_log()
        return path


def main():
    parser = argparse.ArgumentParser(description="Playwright QA walkthrough of the study flow")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("QA_BASE_URL", "http://localhost:5055"),
        help="App root (default: $QA_BASE_URL or http://localhost:5055)",
    )
    parser.add_argument("--join-url", help="Study join link; omit to create a study")
    parser.add_argument("--prolific-pid", help="Join as a Prolific participant with this PROLIFIC_PID (24 hex)")
    parser.add_argument("--prolific-code", help="Completion code written into the created study (Prolific path)")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Study settings JSON used to create a study and to name the approaches",
    )
    parser.add_argument(
        "--widths", default=DEFAULT_WIDTHS, help=f"Screenshot widths (default: {DEFAULT_WIDTHS})"
    )
    parser.add_argument("--movies", type=int, default=5, help="Movies to pick in elicitation")
    parser.add_argument(
        "--approaches", type=int, default=0, help="Stop after this many approaches (0 = all)"
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Screenshot directory")
    parser.add_argument(
        "--show-resolution-gate",
        action="store_true",
        help="Keep the minimum-resolution overlay in narrow screenshots",
    )
    parser.add_argument("--headed", action="store_true", help="Show the browser window")
    parser.add_argument("--slow-mo", type=int, default=0, help="Delay per action in ms")
    parser.add_argument(
        "--timeout",
        type=float,
        default=300,
        help="Seconds to wait for slow server steps (model load, recommendations)",
    )
    parser.add_argument(
        "--action-timeout", type=float, default=15, help="Seconds to wait for a UI element"
    )
    parser.add_argument(
        "--settle-ms", type=int, default=400, help="Pause after resizes and updates"
    )
    parser.add_argument(
        "--check-events",
        action="store_true",
        help="After the walk, download the anonymised event export (admin login from "
        "QA_ADMIN_EMAIL/QA_ADMIN_PASSWORD) and assert per-type event counts",
    )
    parser.add_argument(
        "--two-tabs",
        action="store_true",
        help="Open a second tab on the first steering page and click in both at once "
        "(the export check then proves the log is gap-free and duplicate-free)",
    )
    parser.add_argument(
        "--inprocess",
        action="store_true",
        help="No server: the app answers inside this process with the stubbed recommender of qa/ui_inprocess.py "
        "(no torch, no port); --base-url is ignored. Checks that need the real models are skipped with a reason",
    )
    parser.add_argument("--work", help="--inprocess: folder for the test databases (default: a new temp folder)")
    parser.add_argument(
        "--skin", choices=("light", "dark"), default="light",
        help="The steering page's look, written as the study setting steering_theme through the create route "
        "(default light, what participants get; dark is the study setting for the dark look)",
    )
    parser.add_argument(
        "--early-finish", choices=("none", "all"), default="none",
        help="'all': every block ends in round 2 with 'Finish with this list' (a change waiting is dropped); 'none' (default): "
        "every block runs to its final list. Run both: the two entry channels of the README use one each",
    )
    args = parser.parse_args()

    walk = Walkthrough(args)
    log_path = walk.run()
    counts = walk.log.get("counts", {})
    print(f"[qa] done: {counts}", flush=True)
    print(f"[qa] screenshots and log in {log_path.parent}", flush=True)


if __name__ == "__main__":
    main()
