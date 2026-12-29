# results/token-record/configs.py: six replies (three held-out prompts, sampled and greedy) on each engine configuration, a token record each.
#   python3 results/token-record/configs.py plain full spec-n5 (from ds-completion/; the records go to data/token-record/), then
#   tests/token_diff.py data/token-record/{plain0,full0,spec-n50}.tsv
import sys,time
sys.path.insert(0,'tests')
import engine as eng
P=eng.heldout(); out='data/token-record'
reqs=[(f'gen n={n} temp={t} top_p={p} seed=1',k) for t,p in((1,0.95),(0,1)) for k,n in(('tcp-udp',200),('py-lru',200),('zh-travel',150))]
for c in sys.argv[1:]:
    name,_,more=c.partition(':')
    eng.CONFIGS['x']=eng.CONFIGS[name]+(more.split(',') if more else [])+([] if 'no-token-record' in more else ['--token-log',f'{out}/{name}{len(more)}.tsv'])
    e=eng.Engine('x',f'{out}/{name}{len(more)}.err'); print(time.strftime('%T'),c,'ready',round(e.load_s,1),flush=True)
    for h,k in reqs:
        a=e.request(h,eng.render(P[k][0],P[k][2])); 
        if a is None: print('NO REPLY',e.said); break
        print(' ',h[4:24],k,len(a.ids),eng.fnv1a64_ids(a.ids),round(len(a.ids)/float(a.end['gen_s']),1),flush=True)
    print('exit',e.close(),flush=True)
