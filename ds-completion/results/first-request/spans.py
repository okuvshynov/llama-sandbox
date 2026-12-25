"""Step 380: where a 30,507-token prompt's time goes, as an engine's first request (long.trace.json) and after a short one
(short-long.trace.json): the spans that differ most. The traces: data/first-request/, not in git.   spans.py > spans.txt"""
import json,re,collections,statistics as st
T={}
for f in ('long','short-long'):
    ev=json.load(open(f'data/first-request/{f}.trace.json')); ev=ev['traceEvents'] if isinstance(ev,dict) else ev
    names={e['tid']:e['args']['name'] for e in ev if e.get('ph')=='M' and e['name']=='thread_name'}
    X=[e for e in ev if e.get('ph')=='X']
    # the long prompt: from the first 'layer 0' unit until the next verify
    u=[e for e in X if e['tid']==2 and re.match(r'layer \d+ [AB]? ?front|layer \d+ front',e['name'])]
    a=min(e['ts'] for e in u); b=max(e['ts']+e['dur'] for e in u)
    r=collections.defaultdict(list)
    for e in X:
        if a<=e['ts']<=b: r[(e['tid'],re.sub(r' [AB]\b','',re.sub(r' L\d+|layer \d+','',e['name'])))].append(e['dur'])
    T[f]=r; print(f,'prompt span %.1f s'%((b-a)/1e6))
rows=[]
for k in set(T['long'])|set(T['short-long']):
    A,B=T['long'].get(k,[0]),T['short-long'].get(k,[0]); rows.append((sum(B)-sum(A),k,A,B))
rows.sort(key=lambda r:-abs(r[0]))
for d,k,A,B in rows[:22]: print('%+7.2f s  %-36s tid %2d %-34s  long %7.2f s med %6.0f p90 %6.0f | short first %7.2f s med %6.0f p90 %6.0f us'%(d/1e6,k[1][:36],k[0],names.get(k[0],'')[:34],sum(A)/1e6,st.median(A),sorted(A)[int(.9*len(A))],sum(B)/1e6,st.median(B),sorted(B)[int(.9*len(B))]))
