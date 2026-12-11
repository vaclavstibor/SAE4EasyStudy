#!/usr/bin/env python3
"""Create one steering study from a config file on a RUNNING dev server and print its participant link (stdlib only).

For a hand walk-through with exact keys, for example the earlier behaviour (qa/configs/study_s_t_c_legacy_ui.json). It does what
the create form does: log in, post the settings JSON to /create-user-study. It never touches a database file itself.
Use it only on the QA server of the Mac (a separate DATABASE_URL), never on a deployment.

  QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough \
  python qa/create_study.py --base-url http://localhost:5055 --config qa/configs/study_s_t_c_legacy_ui.json
  # a preview for narrow windows (the 1280 px gate would cover the page):  --set min_resolution_width=0

The study may still be inactive: activate it in the administration page, then open the printed link in a private window.
(Written in the container, not run there: the container never starts the server.)
"""

import argparse
import http.cookiejar
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

CSRF_PATTERNS = (
    r'name="csrf_token"\s+value="([^"]+)"',
    r'csrfToken\s*[:=]\s*"([^"]+)"',
    r"X-CSRFToken'\s*:\s*'([^']+)'",
    r"CSRF_TOKEN\s*=\s*'([^']+)'",
)


def csrf(html):
    for pattern in CSRF_PATTERNS:
        match = re.search(pattern, html or "")
        if match:
            return match.group(1)
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:5055")
    ap.add_argument("--config", required=True, help="a study config, e.g. qa/configs/study_s_t_c_legacy_ui.json")
    ap.add_argument("--signup", action="store_true", help="sign the QA account up first (dev server only)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override one key of the config, e.g. --set min_resolution_width=0 (a preview study for narrow windows)")
    args = ap.parse_args()
    email, password = os.environ.get("QA_ADMIN_EMAIL", ""), os.environ.get("QA_ADMIN_PASSWORD", "")
    if not email or not password:
        sys.exit("set QA_ADMIN_EMAIL and QA_ADMIN_PASSWORD")
    base = args.base_url.rstrip("/")
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))

    def get(path):
        with opener.open(base + path, timeout=60) as r:
            return r.read().decode("utf-8", "replace")

    def post(path, data, headers=None):
        req = urllib.request.Request(base + path, data=data, headers=headers or {}, method="POST")
        try:
            with opener.open(req, timeout=300) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def form(path, fields):
        token = csrf(get("/login"))
        body = urllib.parse.urlencode(dict(fields, csrf_token=token)).encode()
        return post(path, body, {"Content-Type": "application/x-www-form-urlencoded"})

    if args.signup:
        form("/signup", {"email": email, "password": password})
    form("/login", {"email": email, "password": password})
    token = csrf(get("/sae_steering/create"))
    if not token:
        sys.exit("login failed (no create form): check QA_ADMIN_EMAIL / QA_ADMIN_PASSWORD, or use --signup")
    with open(args.config, encoding="utf-8") as fh:
        conf = json.load(fh)
    conf.pop("_comment", None)
    for item in args.set:
        key, _, raw = item.partition("=")
        conf[key] = json.loads(raw)
    status, text = post("/create-user-study",
                        json.dumps({"parent_plugin": "sae_steering", "config": conf}).encode(),
                        {"Content-Type": "application/json", "X-CSRFToken": token})
    if status >= 400:
        sys.exit("create-user-study failed: HTTP %s %s" % (status, text[:300]))
    studies = [s for s in json.loads(get("/existing-user-studies")) if s.get("parent_plugin") == "sae_steering"]
    newest = max(studies, key=lambda s: s["id"])
    keys = ("selection_scope", "allow_finish_early", "goal_scope", "final_comparison_format", "grid_rows",
            "click_history_editable")
    stored = json.loads(newest.get("settings") or "{}")
    print("study id", newest["id"], "| active:", newest.get("active"), "| initialized:", newest.get("initialized"),
          "| error:", newest.get("error"))
    print("stored keys:", {k: stored.get(k, "(absent: the default applies)") for k in keys})
    print("participant link:", newest.get("join_url"))


if __name__ == "__main__":
    main()
