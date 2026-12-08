#!/usr/bin/env bash
# tasks/39 final report of one arm (copy of final_r9.sh; arms b4796 / b823) (README "完成条件"), plus the README's two observation
# items (r10_observe.py: GigaSpeech empties, crosslingual-es tagged Portuguese; 12.05 / round-9 n6k / the arm). Rest as final_r9.sh: round 7's report-r7/final-r7.sh with 12.05 (the round-7 final runs
# final-r7.sh used) as the comparison column and the arm as the candidate, the arm's runs mapped by gate lane and eval set
# (map_gate_runs.py); plus the 27 delivery suites against 12.05 (g3_compare.py), Arabic retention against 12.05
# (t34_ar_retention.py; a gate row for the pt arm only), the Portuguese report for the pt arm (t34_pt_report.py), and the
# W&B remote state of the training run and every gate run.
# usage: final_r10.sh b4796|b823   (outputs in /workspace/data/ts-overlap-20261119/task39-round10/report-ARM/)
set -u
ARM=$1; case $ARM in b4796) N=19712 ;; b823) N=19464 ;; *) echo "arm b4796|b823"; exit 2 ;; esac
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; A=/workspace/data/ae-runs
NEW=ts-overlap-t39-$ARM-s$N; TAG=t39$ARM-s$N; BASE=ts-overlap-t32-noctxr7-s19332; BTAG=noctxr7-s19332
O=/workspace/data/ts-overlap-20261119/task39-round10/report-$ARM; mkdir -p $O
N7=$A/$BASE/runs; C=$A/$NEW/runs; B=$A/whitebox-merge-v18a-es116inc/runs
PY=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv/bin/python; AESRC=/workspace/data/ts-overlap-20261119/ar-baseline/amphion-eval-0.15.0-ca7d87f
S2=/workspace/data/ts-overlap-20261119/task32-stage2; R=$S2/report-allspk; R5=$S2/report-r5; R6=$S2/report-r6; SCMP=$E/scripts/summary_compare.py
# the round-7 gate runs final-r7.sh used
R7AF=run-20261205T025012Z-f3294c6e; R7ES=run-20261205T025012Z-8b379878; R7HW=run-20261205T041707Z-24d3b42d
R7MT="run-20261205T025012Z-f6d98cbc run-20261205T030535Z-7d9c3351 run-20261205T030949Z-57bfc118 run-20261205T031550Z-8a93b36a"
R7TS="run-20261205T025013Z-4f83500b run-20261205T030010Z-a9c78dce run-20261205T025816Z-ad12c189 run-20261205T030854Z-d533eeb9"
R7SC=run-20261205T031221Z-59f48492; R7AR=run-20261205T040140Z-0a8897cc
declare -A M
while read -r o n; do M[$o]=$n; done < <(python3 $E/scripts/map_gate_runs.py $BASE $BTAG $NEW $TAG $R7AF $R7ES $R7HW $R7MT $R7TS $R7SC $R7AR)
for o in "${!M[@]}"; do echo "$o -> ${M[$o]}"; done | sort > $O/runmap.txt
grep -q MISSING $O/runmap.txt && { echo "missing runs:"; grep MISSING $O/runmap.txt; exit 3; }
m() { local out=; for x in "$@"; do out+="${out:+,}$C/${M[$x]}"; done; echo "$out"; }
b() { local out=; for x in "$@"; do out+="${out:+,}$N7/$x"; done; echo "$out"; }
cd $O
echo "== nonspeech gate (blank stratum, vs 11.17 same stack)"
for c in "$ARM $C/${M[$R7AF]} $C/${M[$R7HW]}" "r1205 $N7/$R7AF $N7/$R7HW"; do set -- $c
  echo "-- $1"; python3 -I $E/scripts/t34_nonspeech_gate.py $E/tasks/34-stage3-llm-portuguese/cause-1204/gigaspeech-test-empty-strata-v1.tsv \
    --plain ${2#$A/} whitebox-merge-v18a-es116inc/runs/run-20261128T184945Z-da779d94 --hotword ${3#$A/} whitebox-merge-v18a-es116inc/runs/run-20261204T083927Z-9ae4e5f7
done > nonspeech-gate.txt 2>&1
echo "== meeting"; $PY -I $E/scripts/meeting_fa_report.py --model r1117=$B/run-20261128T191447Z-e116683c,$B/run-20261128T194040Z-5e3307a1,$B/run-20261128T191547Z-543f1fa1,$B/run-20261128T192921Z-b63a0d30 \
  --model r1205=$(b $R7MT) --model $ARM=$(m $R7MT) --records /workspace/data/datasets/ts_asr_real/versions/meeting-v5-20261125 --out meeting.json > meeting.txt 2>&1; echo "meeting rc=$?"
echo "== pboot vs 11.17"; $PY -I $R/pboot_np.py $AESRC $B/run-20261128T184945Z-da779d94,$B/run-20261128T191341Z-42ceeab6 r1205=$(b $R7AF $R7ES) $ARM=$(m $R7AF $R7ES) > plainasr-vs-1117.txt 2>&1; echo "pboot rc=$?"
echo "== plain ASR zh/en"; python3 -I $SCMP r1117v6,r1205,$ARM run-20261128T184945Z-da779d94 $R7AF ${M[$R7AF]} 2>&1 | grep -E "^\('asr', '(Chinese|English)'\)" > plainasr.txt
echo "== tags"; $PY -I $E/scripts/lang_tag_report.py r1205=$(b $R7AF $R7ES) $ARM=$(m $R7AF $R7ES) > lang-tags.txt 2>&1
echo "== TS (v12, en, es, customer) vs 11.17"; set -- $R7TS
for base in run-20261128T184947Z-f069bc7d run-20261128T190203Z-230c2cf2 run-20261128T193034Z-37ed636a run-20261128T191231Z-164814cf; do
  python3 -I $SCMP r1117v6,r1205,$ARM $base $1 ${M[$1]} 2>&1 | grep "^('ts_asr"; shift; done > ts.txt
echo "== es asr"; python3 -c "
import json
for n, d in [('r1205', '$N7/$R7ES'), ('$ARM', '$C/${M[$R7ES]}')]:
    m = json.load(open(d + '/summary.json'))['metrics']
    e = sum(v['errors'] for k, v in m.items() if '/asr/' in k); r = sum(v['reference_units'] for k, v in m.items() if '/asr/' in k)
    print(n, round(100 * e / r, 4))" > es-asr.txt 2>&1
V12=${R7TS%% *}
echo "== v12 overlap"; $PY -I $E/scripts/v12_overlap_boot.py $B/run-20261128T184947Z-f069bc7d/samples.jsonl $B/run-20261128T184947Z-f069bc7d r1205=$N7/$V12 $ARM=$C/${M[$V12]} 2>&1 | grep ">=0.9" > v12-overlap.txt
echo "== scene"; $PY -I $E/scripts/sceneasr_drop_pairs.py /workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-grpo-20261120/scripts r1117=$B/run-20261128T231208Z-59731251 r1205=$N7/$R7SC $ARM=$C/${M[$R7SC]} 2>&1 | tail -5 > sceneasr-drops.txt
ORIG=$(ls -d $A/*/runs/run-20261128T124715Z-e5e6c908)
echo "== arabic"; ( cd $S2 && $PY -I report-asrce/ar_vs_orig.py $AESRC $ORIG r1205=$N7/$R7AR $ARM=$C/${M[$R7AR]} 2>&1 | grep -E "==|ALL|CV\+FLEURS|common_voice|fleurs|mgb2" ) > ar-vs-orig.txt
python3 -c "
import json
for n, d in [('r1205', '$N7/$R7AR'), ('$ARM', '$C/${M[$R7AR]}')]:
    t = a = 0
    for l in open(d + '/predictions.jsonl'):
        p = json.loads(l)
        if p.get('task') != 'asr': continue
        t += 1; a += p.get('predicted_language') == 'Arabic'
    print(n, 'ar-asr-test tagged Arabic', a, '/', t, f'{100 * a / t:.2f}%')" >> ar-vs-orig.txt
echo "== arabic retention vs 12.05"; $PY -I $E/scripts/t34_ar_retention.py $NEW $TAG $BASE:$BTAG > ar-retention.txt 2>&1
echo "== en / gigaspeech decompose"; ( cd $R5 && $PY -I en_decompose.py $AESRC r1117=$B/run-20261128T184945Z-da779d94 r1205=$N7/$R7AF $ARM=$C/${M[$R7AF]} ) > en-decompose.txt 2>&1
( cd $R5 && $PY -I gs_decompose.py $AESRC r1117=$B/run-20261128T184945Z-da779d94 r1205=$N7/$R7AF $ARM=$C/${M[$R7AF]} ) > gigaspeech-decompose.txt 2>&1
echo "== zh norms"; $PY -I $R6/zh_norms.py r1117=$B/run-20261128T184945Z-da779d94/predictions.jsonl r1205=$N7/$R7AF/predictions.jsonl $ARM=$C/${M[$R7AF]}/predictions.jsonl > zh-norms.txt 2>&1
echo "== G3: 27 delivery suites vs 12.05"; $PY -I $E/scripts/g3_compare.py $BASE:$BTAG-d27 $NEW:$TAG-d27 $O/g3 > g3.log 2>&1; echo "g3 rc=$?"; head -1 g3.log
echo "== Portuguese"; $PY -I $E/scripts/t34_pt_report.py $NEW $TAG > pt-report.txt 2>&1; echo "pt rc=$?"
echo "== observations (not gates)"; python3 -I $E/scripts/r10_observe.py r1205=$BASE n6k=ts-overlap-t37-n6k-s21339 $ARM=$NEW > observe.txt 2>&1; cat observe.txt
echo "== W&B remote (first upload what the nodes left pending)"
for l in $E/configs/eval-$TAG-*/logs; do [ -f $l/wandb-sync.txt ] && echo "$l: $(/workspace/workspace/mingdong/scratch/acp-dev/extnet.sh bash $E/scripts/wandb_backfill.sh $l | tr '\n' ' ')"; done
ids=$(ls $C | grep '^run-')  # NEW is this arm's own cache name: every run under it is one of its gate runs
train=$(ls -d $E/tasks/39-round10/attempts-$ARM/001/wandb/run-*-AmphionASR-* | head -1 | sed 's#.*/run-[0-9_]*-##')
eval "$(grep '^export wandb_token=' ~/.bashrc)"; export WANDB_API_KEY=$wandb_token
/workspace/workspace/mingdong/scratch/acp-dev/extnet.sh /workspace/workspace/mingdong/miniconda3/envs/oal-train/bin/python - $train $ids <<'PY' > wandb.txt 2>&1
import collections, sys, wandb
api = wandb.Api(timeout=60); st = collections.Counter(); bad = []
train, *ids = sys.argv[1:]
r = api.run(f"1016097967-amphion/open-audio-llm/{train}")
print("training", train, r.state, "global_step", r.summary.get("global_step") or r.summary.get("train/global_step"))
for rid in ids:
    try:
        r = api.run(f"1016097967-amphion/open-audio-llm/{rid}")
        n = len([k for k in r.summary.keys() if not k.startswith("_")]); st[(r.state, n > 0)] += 1
        if r.state != "finished" or n == 0: bad.append((rid, r.state, n))
    except Exception as e:
        st["missing"] += 1; bad.append((rid, "missing", str(e)[:60]))
print("eval runs", dict(st)); print("not finished / no metrics / missing:", bad)
PY
tail -3 wandb.txt
echo ALLDONE
