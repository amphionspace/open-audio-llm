"""G3 on the delivery-v3 gate (configs/delivery-v3): g3_compare.py's rules unchanged (paired bootstrap, 0.5-point margin,
2 points for scene-ts / chime4, FA-miss threshold moves), suites = every delivery-v3 template except the LSM observation
lane, identified by the template's eval set / data config, scored with amphion-eval 84a4540 (the v3 gate's).
usage: g3_compare_v3.py BASE_NAME:TAG CAND_NAME:TAG OUT_DIR   (TAG = the job tag, e.g. r1205; matches all its lanes)"""
import importlib.util, json, sys, tempfile
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g3_compare", HERE / "g3_compare.py")
g3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g3)
g3.AE = "/workspace/data/ts-overlap-20261119/ae-84a4540-venv/bin/ae"
V3 = HERE.parent / "configs/delivery-v3"
tmp = Path(tempfile.mkdtemp(prefix="g3v3-"))
suites = []
for d in ("d27", "ar", "pt", "pair", "ctx", "meeting"):
    for t in sorted((V3 / d).glob("after-training-*.yaml")):
        key = t.name[len("after-training-"):-5]
        key = key if d == "d27" else f"{d}-{key}"
        (tmp / key).mkdir()
        (tmp / key / "run.json").write_text(json.dumps({"config": yaml.safe_load(t.read_text())}))
        suites.append((key, key, None))
g3.mdc.SUITES = suites
g3.mdc.run_dir = lambda key: tmp / key
if __name__ == "__main__":
    g3.main()
