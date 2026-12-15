"""tasks/43: GPT-6.3 listens to the audit items the two engines could not confirm (two_engine_check.py --all writes them
to OUT.todo.json), in batches of a few items, one Codex session each. A batch only starts while the stream can still
pass: once more than MAX_BAD items are judged gating errors (isolated word slips do not gate, user 2026-12-14), the audit has failed whatever the rest says, so it stops
(nothing left to pay for). Answers are merged into AUDIT_DIR/answers-gpt.json (amphion-data review format).
A passing stream still needs every item heard, so ordering the todo list by doubt changes only the cost of a fail.
usage: gpt_audit_batches.py AUDIT_DIR TODO_JSON [--batch 8] [--max-bad 2]"""
import argparse
import json
import subprocess
from pathlib import Path

PROMPT = """硬性约束：除当前目录外一切只读；不改任何仓库、不提交、不占 GPU、不安装软件、不联网。

任务：训练数据抽样听审。读当前目录 review-spec.json：每个 item 是训练时真正喂给模型的一条样本——context 里有“训练答案”（模型要学着输出的文字，"language X<asr_text>" 之后是正文；"language None<asr_text>" 表示应该什么都不输出）和模式（asr 普通识别：转写所有听得清的人；asr_hotwords 带热词的普通识别；ts_asr 目标说话人识别：只转注册音那个人的话，他没说话就应为空）。players 里是音频文件路径（TS 样本先是注册音，再是混合音）。

请判断“训练答案和你听到的是否一致”，只能从下面六个里选一个，choice 原样照抄「」里的文字：
- 「答案与音频一致」
- 「只有零散字词错」：其余逐字正确，只有个别字词不对（同音字、错别字、拼写、多或少一个词）。
- 「答案多了不该转的内容」：例如 TS 把别人的话写进来、写了音频里没有的一段。
- 「答案少了该转的内容」：漏了一段听得清的话（另一个人的话、半句以上），或有人说话却标成空。
- 「整句对不上 / 翻译或改写」：答案和说的不是同一句，或是翻译、改写成别的说法（例如方言改写成标准语）。
- 「听不清 / 不该进训练」：你判断不了，或音频不适合训练。
判断标准：普通识别要转所有听得清的话，背景里听得清的别人的话没转算“答案少了该转的内容”；听不清的人群声、笑声、音乐、噪声应为空；歌声与说话同时出现只转说话（唱词不算漏）；只漏了听得清的语气词（嗯、啊、uh）算一致；TS 只转注册人；小的标点和数字写法（“10” 与“十”）差异算一致。

怎么听：用 exec 执行 `base64 --wrap=0 -- <文件>` 把音频作为音频内容交给你，一次只听一个文件，不要拼接；不要用本地语音识别模型、ffprobe、频谱工具代替听。听不懂的语言，能判断是否有语音、是否像目标说话人即可，文字对不上就选「听不清 / 不该进训练」并在 note 写明“语言听不懂”。没听到就如实说，不要编。

每听完一条就把结果合并写进当前目录 answers-gpt.json：{"answers": {item 的 id: {"choice": 上面之一, "note": "依据，60 字以内"}}}，每个 item 都要有。
"""
CODEX = ["/workspace/data/ts-overlap-20261119/task37-round9/plainenv.sh", "codex", "exec", "-m", "gpt-6.3-astra",
         "--enable", "file_backed_tool_audio", "--skip-git-repo-check"]
MATCH, MINOR, UNSURE = "答案与音频一致", "只有零散字词错", "听不清 / 不该进训练"
# A first-pass 「听不清」 is only triage: it goes to the second-level review (second_level.py, task README rule of
# 2026-12-14) and counts toward stopping only once that review keeps it a gating error.
# Items of the user's blind subset (user-subset.json, round-7 rule of 2026-12-15) are settled by the user, not here.
SUBSET = set()
GATING = lambda answers: sum(v["choice"] not in (MATCH, MINOR, UNSURE) for k, v in answers.items() if k not in SUBSET)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit_dir")
    p.add_argument("todo")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-bad", type=int, default=2)
    a = p.parse_args()
    audit = Path(a.audit_dir)
    if (audit / "user-subset.json").exists():
        SUBSET.update(json.loads((audit / "user-subset.json").read_text())["ids"])
    spec = json.loads((audit / "review-spec.json").read_text())
    todo = json.loads(Path(a.todo).read_text())
    by_id = {i["id"]: i for i in spec["items"]}
    items = [by_id[i] for i in todo]  # in the todo order (most doubtful first: a failing stream stops soonest)
    out = audit / "answers-gpt.json"
    answers = json.loads(out.read_text())["answers"] if out.exists() else {}
    for b in range(0, len(items), a.batch):
        bad = GATING(answers)
        if bad > a.max_bad:
            print(f"{audit.name}: {bad} not matching > {a.max_bad}, the audit fails; stopped", flush=True)
            return
        batch = [i for i in items[b:b + a.batch] if i["id"] not in answers]
        if not batch:
            continue
        work = audit / "gpt" / f"b{b // a.batch:02d}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "review-spec.json").write_text(json.dumps(spec | {"items": batch}, ensure_ascii=False, indent=1))
        with open(work / "codex.log", "w") as log:
            subprocess.run(CODEX + ["-C", str(work), "-o", str(work / "last.md"), "-"], input=PROMPT, text=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=3 * 3600)
        got = json.loads((work / "answers-gpt.json").read_text())["answers"] if (work / "answers-gpt.json").exists() else {}
        answers.update({k: v for k, v in got.items() if k in {i["id"] for i in batch}})
        out.write_text(json.dumps({"answers": answers}, ensure_ascii=False, indent=1))
        missing = [i["id"] for i in batch if i["id"] not in answers]
        print(f"{audit.name} batch {b // a.batch}: {len(batch) - len(missing)}/{len(batch)} answered, "
              f"{GATING(answers)} gating errors so far (+{sum(v['choice'] == UNSURE for v in answers.values())} triaged), "
              f"missing {missing}", flush=True)
    print(f"{audit.name}: done, {len(answers)} answered of {len(items)}", flush=True)


if __name__ == "__main__":
    main()
