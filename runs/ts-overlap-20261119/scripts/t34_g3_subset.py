"""tasks/34 (README "中途两点补测"): g3_compare.py on a subset of the 27 delivery suites, for candidates that ran only some of
them (job_t34_d27mid.sh). Same runs lookup, bootstrap, margins and output (OUT_DIR/g3.md, g3.json) as g3_compare.py.
usage: t34_g3_subset.py SUITE[,SUITE...] BASE_NAME[:TAG] CAND_NAME[:TAG] OUT_DIR   (amphion-eval python -I)
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("g3_compare", Path(__file__).with_name("g3_compare.py"))
g3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g3)
keys = sys.argv[1].split(",")
g3.mdc.SUITES = [s for s in g3.mdc.SUITES if s[0] in keys]
assert len(g3.mdc.SUITES) == len(keys), ("unknown suite", keys, [s[0] for s in g3.mdc.SUITES])
sys.argv = [sys.argv[0]] + sys.argv[2:]
g3.main()
