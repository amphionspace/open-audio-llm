"""Delivery-v3 gate runs of one model: for every configs/delivery-v3 template (suite key "dir/name"), the newest complete
run of NAME whose served model starts with TAG- (g3_compare.py's find: TAG r1205 also takes r1205-v3fix reruns).
Prints "suite run_dir" lines, or "suite MISSING".
usage: v3_runs.py NAME:TAG   (amphion-eval python -I)"""
import importlib.util, sys
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g3_compare", HERE / "g3_compare.py")
g3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g3)
for t in sorted((HERE.parent / "configs/delivery-v3").glob("*/after-training-*.yaml")):
    key = f"{t.parent.name}/{t.stem[len('after-training-'):]}"
    try:
        print(key, g3.find(sys.argv[1], g3.identity(yaml.safe_load(t.read_text()))))
    except SystemExit:
        print(key, "MISSING")
