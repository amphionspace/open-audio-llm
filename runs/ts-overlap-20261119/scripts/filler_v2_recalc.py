# Recompute filler pos miss / neg false-output of the v17 baseline runs on the filler-v2 / filler-own-v2 subsets (12-08: 29 bad windows removed), by record ID; v1 rows reproduce ae report.csv.
import json,gzip,glob,re,sys
V='/workspace/data/datasets/ts_asr_real/versions'
def ids(ver):
    out=set()
    for f in glob.glob(f'{V}/{ver}/records/*.jsonl.gz'):
        for l in gzip.open(f,'rt'):
            r=json.loads(l); sp=r['audio_slots'][0]['ref']['split']
            rid=r.get('id') or r.get('record_id') or r.get('window')
            out.add(f"{sp}:{rid}" if ':' not in str(rid) else rid)
    return out
keep=ids('filler-v2-20261208')|ids('filler-own-v2-20261208')
print('v2 ids',len(keep), 'sample', sorted(keep)[:2])
empty=lambda t: re.sub(r'[\W_]+','',t or '')==''
runs={'11.17':'whitebox-merge-v18a-es116inc/runs/run-20261208T093109Z-1ae9535d','12.05':'ts-overlap-t32-noctxr7-s19332/runs/run-20261208T093109Z-d724b10a','阶段1终点':'ts-overlap-t31-dialog-s30000/runs/run-20261208T093109Z-0db0b751'}
for name,r in runs.items():
    c={}
    for l in open(f'/workspace/data/ae-runs/{r}/predictions.jsonl'):
        p=json.loads(l); i=p['id']
        if not i.startswith('filler-'): continue
        sp=i.split(':')[0]; kind='pos' if sp.endswith('-pos') else 'neg'
        bad = empty(p['prediction']) if kind=='pos' else not empty(p['prediction'])
        for sub,ok in (('v1',True),('v2',i in keep)):
            if ok:
                k=(sub,kind,sp); n,b=c.get(k,(0,0)); c[k]=(n+1,b+bad)
    for sub in ('v1','v2'):
        for kind in ('pos','neg'):
            ks=[k for k in c if k[0]==sub and k[1]==kind]; n=sum(c[k][0] for k in ks); b=sum(c[k][1] for k in ks)
            per=' '.join(f"{k[2].split('-')[1]}={c[k][1]}/{c[k][0]}" for k in sorted(ks))
            print(f"{name} {sub} {kind} {b}/{n}={100*b/n:.1f}% [{per}]")
