"""CPU check of ft_enc_replay.Scenes.pair's construction on N simulated present scenes (train_final4)."""
import collections, dataclasses, random, sys
from pathlib import Path
import numpy as np
R = Path("/workspace/data/ts-overlap-20261119/task31-stage1/runtime")
sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "tse"))
import tse_data
recipe, pools, splits, n_spk = tse_data.setup("train_final4")
rng = random.Random(7); c = collections.Counter(); ex = []
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
while c["scenes"] < N:
    split = rng.choice(splits)
    if split["params"].get("hard"): continue
    try: plan = tse_data.mixer.plan_scene(rng, split["params"], pools, None)
    except (tse_data.mixer.PlanError, IndexError, ValueError): continue
    if plan["params"].get("mix_effect") or not any(t.role == "target" for t in plan["tracks"]): continue
    c["scenes"] += 1
    t, o, n = tse_data.stems(plan, tse_data.build, tse_data.mixer); m = t + o + n
    params = plan["params"]; ipool = pools[params.get("interferer_pool", params.get("target_pool", "mixed"))]
    cands = [k for k, tr in enumerate(plan["tracks"]) if tr.role == "interferer" and tr.speaker in ipool["speakers"]
             and sum(u.duration for u, _ in tr.items) >= 1.5 and tse_data.build._label_text(tr.items).strip()]
    if not cands: c["none"] += 1; continue
    k = rng.choice(cands); spk = plan["tracks"][k].speaker
    p2 = {key: v for key, v in plan.items() if not key.startswith("enroll")}
    p2["tracks"] = [dataclasses.replace(tr, role="target" if j == k else "interferer") for j, tr in enumerate(plan["tracks"])]
    p2["target_speaker"] = spk
    try:
        used = {u.id for tr in p2["tracks"] for u, _ in tr.items}
        p2["enroll_utt"] = tse_data.mixer._enroll_utt(rng, ipool["speakers"][spk], used)
        tse_data.mixer._plan_enrollment(rng, params, pools, ipool, p2, spk)
    except Exception as err:
        c["plan_error:" + type(err).__name__] += 1; continue
    t2, o2, n2 = tse_data.stems(p2, tse_data.build, tse_data.mixer)
    if not np.allclose(t2 + o2 + n2, m, atol=1e-6): c["mix_differs"] += 1; continue
    load = lambda utt: tse_data.build.read_audio(utt.path)
    e = tse_data.mixer.render_enrollment(p2, load, lambda p: tse_data.sf.read(p, dtype="float32")[0], lambda kind, path: tse_data.build._cached_noise(path))
    assert p2["enroll_utt"].speaker == spk if hasattr(p2["enroll_utt"], "speaker") else True
    assert p2["enroll_utt"].id not in used
    c["made"] += 1
    if len(ex) < 3: ex.append((split["name"], tse_data.build._label_text([x for tr in plan["tracks"] if tr.role == "target" for x in tr.items])[:40], tse_data.build._label_text(p2["tracks"][k].items)[:40], round(len(e) / 16000, 2), round(float(np.abs(t2).max()), 3)))
print(dict(c)); [print(x) for x in ex]
