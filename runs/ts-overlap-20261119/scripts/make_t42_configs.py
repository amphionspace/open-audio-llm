"""tasks/42 (README "修法验证"): two stage-2 arms on 12.05's own recipe (configs/train-t32-stage2-noctx-r7.yaml, from the
stage-1 step-30k dir, 19,332 steps, one node), differing only in the dialogue CE stream:
- nodlg: no dialog_ce (does round 5's stream cause the owner-mode leak?);
- pairdlg: dialog_ce every step, each built dialogue followed by its TS twin (ts_share 1.0, ts_absent 0.15), so the plain-ASR
  dialogues keep about round 7's count (every 2 there) and the same audio also teaches "only the enrolled speaker".
Own checkpoint_root, attempts_dir and W&B name. Writes configs/train-t42-{nodlg,pairdlg}.yaml."""
import re
from pathlib import Path

E = Path(__file__).resolve().parents[1]
base = (E / "configs/train-t32-stage2-noctx-r7.yaml").read_text()
body = base.split("version: 1\n", 1)[1]
dialog = re.search(r"  dialog_ce:\n(?:    .*\n)+", body).group(0)
assert "every: 2" in dialog
for arm, note in (("nodlg", "dialog_ce removed"), ("pairdlg", "dialog_ce every 1 with ts_share 1.0, ts_absent 0.15")):
    text = body
    if arm == "nodlg":
        text = text.replace(dialog, "")
    else:
        text = text.replace(dialog, dialog.replace("every: 2", "every: 1") + "    ts_share: 1.0\n    ts_absent: 0.15\n")
    text = text.replace("/workspace/data/ts-overlap-20261119/task32-stage2/checkpoints-noctx-r7",
                        f"/workspace/data/ts-overlap-20261119/task42-rootcause/{arm}/checkpoints")
    text = text.replace("../tasks/32-stage2-llm-arabic/attempts-noctx", f"../tasks/42-leak-rootcause/attempts-{arm}")
    text = re.sub(r"name: AmphionASR-ts-overlap-t32-noctx-from-t31s30k-r7-\S+",
                  f"name: AmphionASR-ts-overlap-t42-{arm}-from-t31s30k-r7recipe-19332steps-codev7", text)
    head = (f"# tasks/42 arm {arm}: configs/train-t32-stage2-noctx-r7.yaml (12.05's recipe) with {note}; own checkpoint_root,\n"
            f"# attempts_dir and W&B name. Written by scripts/make_t42_configs.py.\nversion: 1\n")
    (E / f"configs/train-t42-{arm}.yaml").write_text(head + text)
    print(arm, "written")
