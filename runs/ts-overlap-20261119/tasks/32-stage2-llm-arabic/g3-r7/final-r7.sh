#!/bin/bash
# Round-7 final analysis (task 32 README "第七轮" 完成条件): round-6 final-r6.sh restricted to S2-noctx, run ids mapped
# r6 -> r7 by data_config (maprun.py), plus the non-speech gate vs 11.17 (plain + hotword, same stack). G3 runs separately.
O=/workspace/data/ts-overlap-20261119/task32-stage2/report-r7; R6=/workspace/data/ts-overlap-20261119/task32-stage2/report-r6; R5=/workspace/data/ts-overlap-20261119/task32-stage2/report-r5
SP=/workspace/workspace/mingdong/.claude/tmp/claude-1001/s/116354067852/scratchpad
cd $SP
E=/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119; A=/workspace/data/ae-runs
N6=$A/ts-overlap-t32-noctxr6-s18947/runs; N7=$A/ts-overlap-t32-noctxr7-s19332/runs; S=$A/ts-overlap-t31-dialog-s30000/runs; B=$A/whitebox-merge-v18a-es116inc/runs
PY=/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv/bin/python; AESRC=/workspace/data/ts-overlap-20261119/ar-baseline/amphion-eval-0.15.0-ca7d87f
R=/workspace/data/ts-overlap-20261119/task32-stage2/report-allspk; SCMP=$E/scripts/summary_compare.py
N6AF=run-20261203T034735Z-6dce7766; N6ES=run-20261203T034815Z-abce8518; N7AF=run-20261205T025012Z-f3294c6e; N7ES=run-20261205T025012Z-8b379878
echo "== nonspeech gate (blank stratum, vs 11.17 same stack)"
for c in "noctxr7 $N7/$N7AF $N7/run-20261205T041707Z-24d3b42d" "noctxr6 $N6/$N6AF $N6/run-20261203T034806Z-b49f65a7"; do set -- $c
  echo "-- $1"; python3 -I $E/scripts/t34_nonspeech_gate.py $E/tasks/34-stage3-llm-portuguese/cause-1204/gigaspeech-test-empty-strata-v1.tsv \
    --plain ${2#$A/} whitebox-merge-v18a-es116inc/runs/run-20261128T184945Z-da779d94 --hotword ${3#$A/} whitebox-merge-v18a-es116inc/runs/run-20261204T083927Z-9ae4e5f7
done 2>&1 | tee $O/nonspeech-gate-final.txt
echo "== meeting"; $PY -I $E/scripts/meeting_fa_report.py --model r1117=$B/run-20261128T191447Z-e116683c,$B/run-20261128T194040Z-5e3307a1,$B/run-20261128T191547Z-543f1fa1,$B/run-20261128T192921Z-b63a0d30 --model noctxr6=$N6/run-20261203T034815Z-269208f8,$N6/run-20261203T040617Z-45d383ba,$N6/run-20261203T041117Z-c08d14ff,$N6/run-20261203T041824Z-2ae8f75e --model noctxr7=$N7/run-20261205T025012Z-f6d98cbc,$N7/run-20261205T030535Z-7d9c3351,$N7/run-20261205T030949Z-57bfc118,$N7/run-20261205T031550Z-8a93b36a --records /workspace/data/datasets/ts_asr_real/versions/meeting-v5-20261125 --out $O/meeting-final.json > $O/meeting-final.txt 2>&1; echo meeting rc=$?
echo "== pboot vs 11.17"; $PY -I $R/pboot_np.py $AESRC $B/run-20261128T184945Z-da779d94,$B/run-20261128T191341Z-42ceeab6 noctxr6=$N6/$N6AF,$N6/$N6ES noctxr7=$N7/$N7AF,$N7/$N7ES > $O/plainasr-vs-1117.txt 2>&1; echo pboot rc=$?; cat $O/plainasr-vs-1117.txt
echo "== plain ASR zh/en (11.17, noctxr6, noctxr7)"; python3 -I $SCMP r1117v6,noctxr6,noctxr7 run-20261128T184945Z-da779d94 $N6AF $N7AF 2>&1 | grep -E "^\('asr', '(Chinese|English)'\)" | tee $O/plainasr-final.txt
echo "== tags"; $PY -I $E/scripts/lang_tag_report.py noctxr6=$N6/$N6AF,$N6/$N6ES noctxr7=$N7/$N7AF,$N7/$N7ES | tee $O/lang-tags-final.txt
echo "== TS (v12, en, es, customer)"; for arm in "noctxr6 run-20261203T034815Z-7a4f6ea0 run-20261203T035940Z-7e69e8a1 run-20261203T035742Z-3222f7ea run-20261203T041009Z-55dd6b69" "noctxr7 run-20261205T025013Z-4f83500b run-20261205T030010Z-a9c78dce run-20261205T025816Z-ad12c189 run-20261205T030854Z-d533eeb9"; do set -- $arm; n=$1; shift; for b in run-20261128T184947Z-f069bc7d run-20261128T190203Z-230c2cf2 run-20261128T193034Z-37ed636a run-20261128T191231Z-164814cf; do c=$1; shift; python3 -I $SCMP r1117v6,$n $b $c 2>&1 | grep "^('ts_asr"; done; done | tee $O/ts-final.txt
echo "== es asr"; python3 -c "
import json,glob
for n,run in [('noctxr6','$N6ES'),('noctxr7','$N7ES')]:
    m=json.load(open(glob.glob(f'/workspace/data/ae-runs/*/runs/{run}')[0]+'/summary.json'))['metrics']
    e=sum(v['errors'] for k,v in m.items() if '/asr/' in k); r=sum(v['reference_units'] for k,v in m.items() if '/asr/' in k); print(n, round(100*e/r,3))" | tee $O/es-asr-final.txt
echo "== v12 overlap"; $PY -I $E/scripts/v12_overlap_boot.py $B/run-20261128T184947Z-f069bc7d/samples.jsonl $B/run-20261128T184947Z-f069bc7d noctxr6=$N6/run-20261203T034815Z-7a4f6ea0 noctxr7=$N7/run-20261205T025013Z-4f83500b 2>&1 | grep ">=0.9" | tee $O/v12-overlap-final.txt
echo "== scene"; $PY -I $E/scripts/sceneasr_drop_pairs.py /workspace/workspace/mingdong/repo/oal-ctx-grpo/runs/zh-ctx-grpo-20261120/scripts r1117=$B/run-20261128T231208Z-59731251 noctxr6=$N6/run-20261203T041341Z-abb2f4fb noctxr7=$N7/run-20261205T031221Z-59f48492 2>&1 | tail -5 | tee $O/sceneasr-drops-final.txt
ORIG=$(ls -d $A/*/runs/run-20261128T124715Z-e5e6c908); N6AR=$N6/run-20261203T034817Z-acf2e50d; N7AR=$N7/run-20261205T040140Z-0a8897cc
echo "== arabic"; cd /workspace/data/ts-overlap-20261119/task32-stage2
$PY -I report-asrce/ar_vs_orig.py $AESRC $ORIG noctxr6=$N6AR noctxr7=$N7AR 2>&1 | grep -E "==|ALL|CV\+FLEURS|common_voice|fleurs|mgb2" | tee $O/ar-vs-orig-final.txt
$PY -I report-asrce/ar_nodigit_gap.py $AESRC $ORIG noctxr6=$N6AR noctxr7=$N7AR 2>&1 | grep pooled | tee $O/ar-nodigit-gap-final.txt
python3 -c "
import json
for n,d in [('noctxr6','$N6AR'),('noctxr7','$N7AR')]:
    t=a=0
    for l in open(d+'/predictions.jsonl'):
        p=json.loads(l)
        if p.get('task')!='asr': continue
        t+=1; a+= p.get('predicted_language')=='Arabic'
    print(n,'ar-asr-test tagged Arabic',a,'/',t,f'{100*a/t:.1f}%')
" | tee -a $O/ar-vs-orig-final.txt
echo "== en decompose"; cd $R5 && $PY -I en_decompose.py $AESRC r1117=$B/run-20261128T184945Z-da779d94 noctxr6=$N6/$N6AF noctxr7=$N7/$N7AF | tee $O/en-decompose-final.txt
echo "== gigaspeech decompose"; $PY -I gs_decompose.py $AESRC r1117=$B/run-20261128T184945Z-da779d94 noctxr6=$N6/$N6AF noctxr7=$N7/$N7AF 2>&1 | tee $O/gigaspeech-decompose-final.txt
echo "== zh norms"; cd $SP && $PY -I $R6/zh_norms.py r1117=$B/run-20261128T184945Z-da779d94/predictions.jsonl noctxr6=$N6/$N6AF/predictions.jsonl noctxr7=$N7/$N7AF/predictions.jsonl 2>&1 | tee $O/zh-norms-final.txt
echo ALLDONE
