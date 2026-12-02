import json,collections,sys
for f in sys.argv[1:]:
    d=json.load(open('data/c231/%s.json'%f))
    ev=d['traceEvents'] if isinstance(d,dict) else d
    tid={}
    for e in ev:
        if e.get('ph')=='M' and e.get('name')=='thread_name': tid[(e['pid'],e['tid'])]=e['args']['name']
    rows=collections.defaultdict(list)
    for e in ev:
        if e.get('ph')=='X': rows[tid.get((e['pid'],e['tid']),'?')].append((e['ts'],e['dur'],e['name']))
    out=[]
    for g in (1,2,3):
        r=sorted(rows['GPU %d experts'%g])[-8000:]
        durs=sorted(x[1] for x in r)
        out.append('die %d mean %.1f p99 %d max %d over-1ms %d'%(g,sum(durs)/8000,durs[7920],durs[-1],sum(1 for x in durs if x>1000)))
    print(f,'|',' | '.join(out))
