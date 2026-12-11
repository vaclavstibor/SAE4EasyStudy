"""Render the study page in the states the jsdom flows need (S, T, C x 9 states, plus a few special pages).

Run from the repository root:  python qa/jsdom/mk.py  (writes html and the extracted scripts to $JSDOM_OUT, default
/tmp/study_ui_jsdom). Needs the torch-free test environment (tests/plugins/steering/test_study_features.py renders the page)."""
import os, re, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from tests.plugins.steering.test_study_features import _render
O = os.environ.get("JSDOM_OUT", "/tmp/study_ui_jsdom")
os.makedirs(O, exist_ok=True)
sys.dont_write_bytecode = True
def recs(n, base=1):
    return [{"movie_idx": base + i, "title": "Movie %d, The (19%02d)" % (base + i, i), "url": "", "overview": "Plot of %d" % (base + i), "metadata": "Drama|Comedy"} for i in range(n)]
feats = [{"id": "cluster_%d" % i, "label": "Concept %d" % i, "description": "d%d" % i, "movie_count": 3} for i in range(1, 17)]
kinds = {"S": ("sliders", ["sliders", "reset"], {}), "T": ("text", ["text", "reset"], {"text_bridge_mode": True, "text_requests_state": {"active": [], "acting": [], "draft_text": "", "shown": []}}), "C": ("examples", ["examples", "reset"], {"click_history": []})}
base = dict(features=feats, block_goal="A light comedy", require_goal=True, grid_columns=10, grid_rows=2, ui_version="study-ui-2026-12-11")
for k, (mode, en, extra) in kinds.items():
    for name, kw in {
        "list1": dict(initial_recs=recs(20), step_state="select"),
        "list1_restored": dict(initial_recs=recs(20), selection_state={"ids": [2, 5], "list_number": 1, "confirmed": False}, step_state="select"),
        "list1_steer": dict(initial_recs=recs(20), preferences_approved=True, step_state="steer", selection_state={"ids": [2], "list_number": 1, "confirmed": True}),
        "list2_select": dict(initial_recs=recs(20,100), iteration=2, step_state="select"),
        "list2_steer": dict(initial_recs=recs(20,100), iteration=2, preferences_approved=True, step_state="steer"),
        "final": dict(initial_recs=recs(20,300), iteration=4, iteration_locked_final=True, step_state="final"),
        "final_done": dict(initial_recs=recs(20,300), iteration=4, iteration_locked_final=True, preferences_approved=True, step_state="final"),
        "legacy1": dict(initial_recs=recs(20), selection_scope="legacy", step_state="steer"),
        "fin_early": dict(initial_recs=recs(20,100), iteration=2, preferences_approved=True, step_state="steer", allow_finish_early=True),
    }.items():
        p = dict(base); p.update(extra); p.update(kw)
        open(f"{O}/{k}_{name}.html", "w").write(_render(mode, en, **p))
print("ok")

feats=[{"id":"cluster_1","label":"War & Historical Drama","description":"d","movie_count":3},{"id":"cluster_2","label":"Women's Stories","description":"d","movie_count":3}]
recs=[{"movie_idx":i,"title":"M%d (1990)"%i,"url":"","overview":"p","metadata":"x"} for i in range(1,21)]
open(O+"/S_amp.html","w").write(_render("sliders",["sliders","reset"],features=feats,initial_recs=recs,iteration=2,preferences_approved=True,step_state="steer",grid_columns=10))

feats=[{"id":"cluster_%d"%i,"label":"Concept %d"%i,"description":"d","movie_count":3} for i in range(1,17)]
recs=[{"movie_idx":100+i,"title":"M%d (1990)"%i,"url":"","overview":"p","metadata":"x"} for i in range(1,21)]
# a reload in the select step of list 2: list 1 picked 3 and 4, one tick (105) already on this list
open(O+"/S_reload_l2_select.html","w").write(_render("sliders",["sliders","reset"],features=feats,initial_recs=recs,iteration=2,
    step_state="select",grid_columns=10,earlier_selection=[3,4],selection_state={"ids":[105],"list_number":2,"confirmed":False}))
open(O+"/C_l2_steer.html","w").write(_render("examples",["examples","reset"],features=feats,initial_recs=recs,iteration=2,preferences_approved=True,
    step_state="steer",grid_columns=10,click_history=[]))
open(O+"/S_l2_select.html","w").write(_render("sliders",["sliders","reset"],features=feats,initial_recs=recs,iteration=2,step_state="select",grid_columns=10))
open(O+"/S_legacy_l2_steer.html","w").write(_render("sliders",["sliders","reset"],features=feats,initial_recs=recs,iteration=2,preferences_approved=True,
    step_state="steer",grid_columns=10,selection_scope="legacy",selection_state={"ids":[105],"list_number":2,"confirmed":True}))
open(O+"/S_every_l2_steer.html","w").write(_render("sliders",["sliders","reset"],features=feats,initial_recs=recs,iteration=2,preferences_approved=True,
    step_state="steer",grid_columns=10,selection_state={"ids":[105],"list_number":2,"confirmed":True}))

for name in sorted(os.listdir(O)):  # extract the inline scripts (node --check, and the pages' own scripts for the flows)
    if name.endswith(".html"):
        h = open(os.path.join(O, name)).read()
        for i, s in enumerate(re.findall(r"<script>(.*?)</script>", h, re.S)):
            open(os.path.join(O, name[:-5] + "_%d.js" % i), "w").write(s)
print("pages in", O)
