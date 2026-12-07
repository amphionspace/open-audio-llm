"""tasks/32 G3: the 27 delivery suites (oal-ctx-grpo zh-ctx-grpo-20261120 make_delivery_configs.py: the 11.17 delivery
package's own validation runs of 2026-11-17) as eval_lanes.sh templates, so both stage-2 arms run them on the gate's stack
(shared/pack-mtp-cap, pinned amphion-eval ca7d87f / scoring v6, reuse off) instead of that line's code-v3 servers and ae
0.14. Each template is the 11.17 run's recorded config with the same edits as make_delivery_configs.py (the resolved
data_config dropped when an eval_set names it, W&B entity / project only, publish off); eval_lanes.sh rewrites the model
name, servers and output root.
usage: make_d27_templates.py   (amphion-eval python; writes configs/d27-templates/d27/after-training-<key>.yaml)
"""
import importlib.util
import json
from pathlib import Path

import yaml

E = Path(__file__).resolve().parents[1]
SRC = Path("/workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-grpo-20261120/scripts/make_delivery_configs.py")
spec = importlib.util.spec_from_file_location("make_delivery_configs", SRC)
mdc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdc)


def main():
    out = E / "configs/d27-templates/d27"
    out.mkdir(parents=True, exist_ok=True)
    for key, suffix, _ in mdc.SUITES:
        run = mdc.run_dir(suffix)
        config = json.loads((run / "run.json").read_text())["config"]
        if config.get("eval_set"):
            config.pop("data_config", None)
        assert not (config.get("parameters") or {}).get("think"), key
        config.update(wandb={"entity": "1016097967-amphion", "project": "open-audio-llm"}, publish={"enabled": False})
        header = f"# G3 交付 27 组：11.17 交付包验证 {run.name} 的配置（scripts/make_d27_templates.py），eval_lanes.sh 只换模型、服务与输出目录。\n"
        (out / f"after-training-{key}.yaml").write_text(header + yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    print(out, len(mdc.SUITES))


if __name__ == "__main__":
    main()
