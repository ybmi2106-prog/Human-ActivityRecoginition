"""Offline package checks. No training is performed here."""
import ast, csv, json
from pathlib import Path
import nbformat
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "recorded"
def rows(file):
    with (R / file).open(newline="") as f:
        return list(csv.DictReader(f))
nb = nbformat.read(ROOT / "notebooks/har_project.ipynb", as_version=4)
nbformat.validate(nb)
for c in nb.cells:
    if c.cell_type == "code":
        ast.parse(c.source)
        assert not c.outputs and c.execution_count is None
ast.parse((ROOT / "src/har_pipeline.py").read_text())
print("PASS: notebook schema, clean outputs and Python syntax")
s = json.loads((R / "splits.json").read_text())
a,b,c = (set(s[k]) for k in ("train_subjects","val_subjects","test_subjects"))
assert [len(a),len(b),len(c)] == [15,6,9]
assert not (a&b or a&c or b&c) and a|b|c == set(range(1,31))
print("PASS: recorded participant split is disjoint and complete")
e = rows("experiments.csv")
assert len(e)==13 and {r['id'] for r in e}=={f'E{i}' for i in range(1,14)}
max_f = max(float(r['val_macro_f1']) for r in e)
selected = min((r for r in e if float(r['val_macro_f1']) >= max_f-.003), key=lambda r:(int(r['parameters']),float(r['val_loss'])))
assert selected['id']=='E7'
print("PASS: recorded experiment count and model selection rule")
p = rows("per_participant.csv")
assert {int(r['participant']) for r in p}==c
assert sum(int(r['windows']) for r in p)==2947
for key,target in [('nn_accuracy',.9325),('svc_accuracy',.9508)]:
    weighted = sum(int(r['windows'])*float(r[key]) for r in p)/2947
    assert abs(weighted-target)<.0002
print("PASS: recorded test window counts and weighted accuracy consistency")
for r in rows("figure_manifest.csv"):
    with Image.open(R / "figures" / r['file']) as im:
        im.verify()
print(f"PASS: {len(rows('figure_manifest.csv'))} recorded PNG figures decode")
print("Scope: static/package checks only; full ML training not executed.")
