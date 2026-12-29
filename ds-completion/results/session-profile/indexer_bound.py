#!/usr/bin/env python3
"""What scoring only layer 20's candidate blocks in layers 24, 28, 32 and 36 could save in a profiled session, at best (step 388).

  python3 results/session-profile/indexer_bound.py OUT      OUT: of tests/session_check.py --out OUT -- --profile

The measured time of attn.indexer times the share of the scores that are masked after they are computed: it takes the time to be in proportion
to the scores. With loads a layer above 20 runs a prompt's last D + 128 (43 - L) tokens (step 347; D, prompt_margin, taken as 384).
"""
import json
import re
import sys

OUT = sys.argv[1]
rows=[json.loads(l) for l in open(OUT+'/replay.jsonl')]; raw=open(OUT+'/engine.txt','rb').read()
C=16384; D=384
G=re.compile(r'attn\.indexer ([\d.]+)')
def frac(n,run):  # run: tokens each indexer layer runs; keys: n/2 for 2,8,14; n for the others
    tot=sum(run[L]*n/2 for L in (2,8,14))+sum(run[L]*n for L in (20,24,28,32,36))
    return sum(run[L]*max(0,n-C) for L in (24,28,32,36))/tot
pi=ps=gi=gs=pt=gt=0; b={}
for i,r in enumerate(rows):
    t=raw[r['from']:rows[i+1]['from'] if i+1<len(rows) else len(raw)].decode('utf8','replace')
    p=sum(float(m[1]) for l in t.splitlines() if l.startswith('# prompt profile') for m in G.finditer(l))/1e3
    g=sum(float(m[1]) for l in t.splitlines() if l.startswith('# verify') for m in G.finditer(l))/1e3
    new=r['prompt_tokens']-r['kept']; load='prompt loads:' in t
    run={L:min(new,D+128*(43-L)) if load and L>=20 else new for L in (2,8,14,20,24,28,32,36)}
    n=r['prompt_tokens']; f=frac(n-new/2 if new>8000 else n,run); fg=frac(n+r['generated']/2,dict.fromkeys(run,1))
    if r['request']==9: print('request 9 (extra full run) left out: indexer',round(p,1)); 
    else: pi+=p; ps+=p*f; pt+=r['prompt_s']; k='<700' if new<700 else '700-3000' if new<3000 else '3000-6000' if new<6000 else '>6000'; x=b.setdefault(k,[0,0,0,0]); x[0]+=1;x[1]+=r['prompt_s'];x[2]+=p;x[3]+=p*f
    gi+=g; gs+=g*fg; gt+=r['gen_s']
print(f'prompts {pt:.0f} s, indexer {pi:.0f}, saved {ps:.0f} = {100*ps/pt:.1f}%'); print(f'generation {gt:.0f} s, indexer {gi:.0f}, saved {gs:.0f} = {100*gs/gt:.1f}%')
for k,x in b.items(): print(k,x[0],'prompts',f'{x[1]:.0f} s, indexer {x[2]:.0f}, saved {x[3]:.1f} = {100*x[3]/x[1]:.1f}%')
for n in (20000,30000,60000,100000,150000,250000): print(n, 'generation: scoring avoided %.0f%%'%(100*frac(n,dict.fromkeys((2,8,14,20,24,28,32,36),1))))
