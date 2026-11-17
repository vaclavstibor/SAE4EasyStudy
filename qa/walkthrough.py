#!/usr/bin/env python3
"""
Headless QA walkthrough of the SAE steering participant flow.

Drives one participant through the study intro, preference elicitation, every
approach (steering iterations, approach questionnaire), the final questionnaire
and the finish page. At each key state it saves full-page screenshots at several
widths, and it logs browser console errors, page errors and failed requests.
See qa/README.md for the setup.

Usage:
    # Join an existing study
    python qa/walkthrough.py --base-url http://localhost:5055 --join-url '<join link>'
    # Create a study from a settings JSON first (admin account from the env)
    QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \\
        python qa/walkthrough.py --base-url http://localhost:5055 \\
        --config qa/configs/study_s_t0_t2.json

Output: qa/screenshots/<NN_step>_<width>.png and qa/screenshots/console.json.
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
        "  ./server/.venv39/bin/python -m pip install playwright\n"
        "  ./server/.venv39/bin/python -m playwright install chromium"
    )

QA_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = QA_DIR / "screenshots"
DEFAULT_CONFIG = QA_DIR / "configs" / "study_s_t0_t2.json"
DEFAULT_WIDTHS = "375,768,1280,1920"
TEXT_REQUEST = "less superhero, more feel-good"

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
        self.base = args.base_url.rstrip("/")
        self.out = Path(args.out)
        self.widths = parse_widths(args.widths)
        self.slow_ms = int(args.timeout * 1000)
        self.counter = 0
        self.navigations = 0
        self.step_name = "setup"
        self.name_to_id = {}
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

    # ------------------------------------------------------------------- admin

    def login(self, page, email, password):
        page.goto(self.url("/login"))
        token = extract_csrf(page.content())
        resp = page.request.post(
            self.url("/login"),
            form={"email": email, "password": password, "csrf_token": token},
        )
        return resp.ok and urlparse(resp.url).path.startswith("/administration")

    def signup(self, page, email, password):
        page.goto(self.url("/login"))
        token = extract_csrf(page.content())
        resp = page.request.post(
            self.url("/signup"),
            form={"email": email, "password": password, "csrf_token": token},
        )
        return resp.ok and urlparse(resp.url).path.startswith("/login")

    def create_study(self, browser):
        """Log in as admin, post the settings JSON as the create form does, return the
        join URL. The create request also runs the plugin's initialization."""
        email = os.environ.get("QA_ADMIN_EMAIL", "")
        password = os.environ.get("QA_ADMIN_PASSWORD", "")
        context = browser.new_context(viewport=DRIVE_VIEWPORT)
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
                before = {
                    s["id"] for s in page.request.get(self.url("/existing-user-studies")).json()
                }
                resp = page.request.post(
                    self.url("/create-user-study"),
                    data=json.dumps({"parent_plugin": "sae_steering", "config": conf}),
                    headers={"Content-Type": "application/json", "X-CSRFToken": token},
                    timeout=self.slow_ms,
                )
                if not resp.ok:
                    detail = f"HTTP {resp.status}: {resp.text()[:300]}"
                    self.issue("create-user-study failed", detail)
                    return None
                studies = page.request.get(self.url("/existing-user-studies")).json()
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
                    page.request.post(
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
        context = browser.new_context(viewport=DRIVE_VIEWPORT)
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
        page.wait_for_url(lambda u: "/sae_steering/steering" in u, timeout=self.slow_ms)

    def walk_pages(self, page):
        approach = 0
        last_label = "approach"
        for _ in range(MAX_PAGES):
            before = self.navigations
            if self.on_path(page, "/sae_steering/steering"):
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

    def approach_label(self, page, index):
        name = ""
        try:
            page.wait_for_selector(".page-header h1", timeout=self.slow_ms)
            name = page.inner_text(".page-header h1").strip()
        except Exception as exc:
            self.issue("approach heading not found", short(exc))
        approach_id = self.name_to_id.get(name) or slug(name or "approach")
        return f"a{index}_{approach_id}"

    # --------------------------------------------------------------- steering

    def steer(self, page, label):
        with self.step(f"{label} initial"):
            page.wait_for_selector(".rec-card", timeout=self.slow_ms)
            self.settle(page)
            badge = page.inner_text("#iteration-badge").strip()
            self.api("page", None, {"approach": label, "badge": badge})
            self.shoot(page, f"{label}_it1_initial")

        with self.step(f"{label} select and approve"):
            self.like(page, 2)
            self.approve(page)

        has_text = page.locator("#text-input").count() > 0
        if has_text:
            with self.step(f"{label} suggestions"):
                self.suggestions(page, label)

        with self.step(f"{label} sliders"):
            self.move_sliders(page, label)

        if has_text:
            with self.step(f"{label} text request"):
                self.text_request(page, label)

        with self.step(f"{label} get recommendations"):
            if self.apply(page):
                self.shoot(page, f"{label}_it2")

        with self.step(f"{label} remaining iterations"):
            for _ in range(MAX_ITERATIONS):
                if self.final_pending(page):
                    break
                self.like(page, 1)
                self.approve(page)
                if not self.apply(page):
                    break

        with self.step(f"{label} complete"):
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

    def text_request(self, page, label):
        page.fill("#text-input", TEXT_REQUEST)
        with page.expect_response(
            lambda r: "/parse-text-steering" in r.url, timeout=self.slow_ms
        ) as info:
            page.click("#parse-text-btn")
        data = safe_json(info.value)
        self.api(
            "parse-text-steering",
            info.value.status,
            {
                "query": TEXT_REQUEST,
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
        self.shoot(page, f"{label}_it1_text_evidence")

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

    # ------------------------------------------------------------- event log

    def check_events(self, browser, join_url):
        """Download the anonymised export of the study and assert the per-type counts."""
        from check_event_export import check_export

        guid = (parse_qs(urlparse(join_url).query).get("guid") or [""])[0]
        email = os.environ.get("QA_ADMIN_EMAIL", "")
        password = os.environ.get("QA_ADMIN_PASSWORD", "")
        context = browser.new_context(viewport=DRIVE_VIEWPORT)
        page = context.new_page()
        try:
            with self.step("event export check"):
                if not self.login(page, email, password):
                    self.issue("admin login failed for the export check")
                    return
                time.sleep(3)  # the last browser events are flushed on page hide
                resp = page.request.get(self.url("/eventlog/admin/export/%s" % guid))
                if not resp.ok:
                    self.issue("export download failed", str(resp.status))
                    return
                n_models = len(json.loads(Path(self.args.config).read_text(encoding="utf-8")).get("models") or [1])
                conf = json.loads(Path(self.args.config).read_text(encoding="utf-8"))
                counts, problems = check_export(
                    resp.body(),
                    approaches=self.args.approaches or n_models,
                    iterations=int(conf.get("num_iterations") or 3),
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
        for idx, model in enumerate(conf.get("models") or []):
            name = model.get("name") or f"Approach {chr(65 + idx)}"
            self.name_to_id[name] = slug(model.get("id") or name)

    def wait_for_server(self):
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
    args = parser.parse_args()

    walk = Walkthrough(args)
    log_path = walk.run()
    counts = walk.log.get("counts", {})
    print(f"[qa] done: {counts}", flush=True)
    print(f"[qa] screenshots and log in {log_path.parent}", flush=True)


if __name__ == "__main__":
    main()
