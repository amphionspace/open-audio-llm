"""tasks/43: second-level review of the items GPT-6.3 first marked 「听不清 / 不该进训练」 (rule fixed in the task README
before use, user 2026-12-14). Every such item is reviewed once more, none skipped:
- with the target track placed before mixing (AUDIT_DIR/clean/<sample>.wav): GPT-6.3 hears the enrollment, that track and
  the training mixture (--gpt, answers-second-gpt.json);
- without it (real recordings): the user listens (--user DIR writes an amphion-data review spec; answers come back as
  that page's answers.json).
--finalize writes answers-final.json: the first-pass answers with each triaged item replaced by its second-level verdict;
one still without a verdict, or judged unresolvable again, stays a gating error. Only this file and the two-engine answers
go to `data-audit check`.
Round 7 (README rule of 2026-12-15): items of AUDIT_DIR/user-subset.json are not triaged here; they go on the user's page
with their original players, and the user's verdict replaces GPT's either way (unanswered = unresolvable).
--no-blind-subset (user 2026-12-15 night: listening no longer holds back the launch, blind listening when free): the
subset items are triaged and judged like the rest.
usage: second_level.py AUDIT_DIR (--gpt | --user DIR | --finalize [--user-answers FILE]) [--no-blind-subset]"""
import argparse
import json
import subprocess
from pathlib import Path

UNSURE = "听不清 / 不该进训练"
PROMPT = """硬性约束：除当前目录外一切只读；不改任何仓库、不提交、不占 GPU、不安装软件、不联网。

任务：训练数据听审的复核。读当前目录 review-spec.json：每个 item 是训练时真正喂给模型的一条目标说话人（TS）样本，context 里有“训练答案”（"language X<asr_text>" 之后是正文）。players 有三条音频，依次是：注册音（目标说话人的声音样本）、混音前目标原句（混进训练音频的那段目标说话人的话，单独一条）、训练混音（模型实际听到的音频，目标和别人的声音、噪声叠在一起）。

问题：训练混音里，答案是否就是注册人说的话。要同时确认三件事：
1. 原句的声音就是注册人（和注册音比）；
2. 答案和原句说的话一致；
3. 原句确实混在训练混音里（能在混音里听出这段话的位置）。
只凭文字相近不算确认。三件事有一件确认不了，就选「听不清 / 不该进训练」，并在 note 写明是哪一件。

choice 只能从下面六个里选一个，原样照抄「」里的文字：
- 「答案与音频一致」
- 「只有零散字词错」：其余逐字正确，只有个别字词不对（同音字、错别字、拼写、多或少一个词）。
- 「答案多了不该转的内容」：例如把别人的话写进来、写了音频里没有的一段。
- 「答案少了该转的内容」：漏了注册人一段听得清的话（半句以上）。
- 「整句对不上 / 翻译或改写」：答案和说的不是同一句，或是翻译、改写成别的说法（例如方言改写成标准语）。
- 「听不清 / 不该进训练」：上面三件事有确认不了的，或音频不适合训练。
只漏了听得清的语气词（嗯、啊）算一致；小的标点和数字写法差异算一致。

怎么听：用 exec 执行 `base64 --wrap=0 -- <文件>` 把音频作为音频内容交给你，一次只听一个文件，不要拼接；不要用本地语音识别模型、ffprobe、频谱工具代替听。听不懂的语言，能判断说话人和大致内容就判，判不了就如实说。

每听完一条就把结果合并写进当前目录 answers-gpt.json：{"answers": {item 的 id: {"choice": 上面之一, "note": "依据，80 字以内"}}}，每个 item 都要有。
"""
CODEX = ["/workspace/data/ts-overlap-20261119/task37-round9/plainenv.sh", "codex", "exec", "-m", "gpt-6.3-astra",
         "--enable", "file_backed_tool_audio", "--skip-git-repo-check"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit_dir")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--gpt", action="store_true")
    g.add_argument("--user")
    g.add_argument("--finalize", action="store_true")
    p.add_argument("--user-answers")
    p.add_argument("--no-blind-subset", action="store_true")
    a = p.parse_args()
    audit = Path(a.audit_dir)
    spec = json.loads((audit / "review-spec.json").read_text())
    first = json.loads((audit / "answers-gpt.json").read_text())["answers"]
    subset = json.loads((audit / "user-subset.json").read_text())["ids"] if (audit / "user-subset.json").exists() and not a.no_blind_subset else []
    triaged = [i for i in spec["items"] if first.get(i["id"], {}).get("choice") == UNSURE and i["id"] not in subset]
    clean = {i["id"]: audit / "clean" / f"{i['title']}.wav" for i in triaged}
    triaged_ids = [i["id"] for i in triaged]
    with_track = [i for i in triaged if clean[i["id"]].exists()]
    without = [i for i in triaged if not clean[i["id"]].exists()]
    if a.gpt:
        work = audit / "second" / "gpt"
        work.mkdir(parents=True, exist_ok=True)
        items = []
        for i in with_track:
            enroll, mixture = i["players"][0], i["players"][-1]
            items.append(i | {"players": [enroll, {"label": "混音前目标原句", "audio": {"path": str(clean[i["id"]])}}, mixture]})
        (work / "review-spec.json").write_text(json.dumps(spec | {"items": items}, ensure_ascii=False, indent=1))
        if not items:
            (audit / "answers-second-gpt.json").write_text(json.dumps({"answers": {}}))
            print(f"{audit.name}: nothing for second-level GPT; {len(without)} need the user")
            return
        with open(work / "codex.log", "w") as log:
            subprocess.run(CODEX + ["-C", str(work), "-o", str(work / "last.md"), "-"], input=PROMPT, text=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=3 * 3600)
        got = json.loads((work / "answers-gpt.json").read_text())["answers"] if (work / "answers-gpt.json").exists() else {}
        got = {k: v for k, v in got.items() if k in {i["id"] for i in items}}
        (audit / "answers-second-gpt.json").write_text(json.dumps({"answers": got}, ensure_ascii=False, indent=1))
        print(f"{audit.name}: second-level GPT {len(got)}/{len(items)} answered; {len(without)} need the user")
    elif a.user:
        out = Path(a.user)
        out.mkdir(parents=True, exist_ok=True)
        blind = [i for i in spec["items"] if i["id"] in subset]
        user_spec = spec | {"id": f"{spec['id']}-second", "title": "训练流听审复核：真实录音",
                            "intro": ["建议先只听注册音和训练样本，想好注册人说了什么，再看训练答案。"] + spec["intro"],
                            "items": blind + without}
        (out / "spec.json").write_text(json.dumps(user_spec, ensure_ascii=False, indent=1))
        print(f"{audit.name}: {len(blind)} blind-subset + {len(without)} triaged items for the user in {out / 'spec.json'}")
    else:
        second = {}
        for path in (audit / "answers-second-gpt.json", Path(a.user_answers) if a.user_answers else None):
            if path and path.exists():
                data = json.loads(path.read_text())
                second |= {k: v for k, v in data.get("answers", data).items() if isinstance(v, dict) and v.get("choice")}
        final = {}
        for k, v in first.items():
            final[k] = second[k] | {"first_pass": v} if v["choice"] == UNSURE and k in second else v
        gpt_only = dict(final)
        user = {}
        if a.user_answers and Path(a.user_answers).exists():
            data = json.loads(Path(a.user_answers).read_text())
            user = {k: v for k, v in data.get("answers", data).items() if isinstance(v, dict) and v.get("choice")}
        for k in subset:
            final[k] = (user[k] if k in user else {"choice": UNSURE, "note": "盲听子集，用户未答"}) | {"gpt": first.get(k)}
        meta = json.loads((audit / "audit-meta.json").read_text())
        (audit / "answers-final.json").write_text(json.dumps({"page": meta["page"], "answers": final},
                                                             ensure_ascii=False, indent=1))
        left = [k for k in triaged_ids if k not in second] + [k for k in subset if k not in user]
        gating = lambda answers: sum(v["choice"] not in ("答案与音频一致", "只有零散字词错") for v in answers.values())
        print(f"{audit.name}: final answers for {len(final)}; triaged {len(triaged)}, blind subset {len(subset)}, "
              f"still without a verdict {len(left)}; GPT answers gating {gating(gpt_only)}, after the user {gating(final)}")


if __name__ == "__main__":
    main()
