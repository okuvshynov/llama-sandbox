# Step 361: a prompt's loads by layer and die, from --trace files: how many, when each die was done, the wait.
#   python3 results/prefill/1221-load-shares/loads.py TRACE.json ...
import json,sys,collections,re
for f in sys.argv[1:]:
    ev=[e for e in json.load(open(f))['traceEvents'] if e['ph']=='X']
    waits={int(re.search(r'layer (\d+)',e['name'])[1]):e for e in ev if e['name'].startswith('waiting for the loads')}
    sub={int(re.search(r'layer (\d+)',e['name'])[1]):e for e in ev if e['name'].startswith('submit the loads')}
    L=collections.defaultdict(lambda:collections.defaultdict(list))
    end=max(e['ts'] for e in waits.values())+1e6
    for e in ev:
        if 21<=e['tid']<=23 and e['name'].startswith('load '):
            l=int(e['name'].split()[1][1:])
            if l in sub and sub[l]['ts']<=e['ts']<=waits[l]['ts']+waits[l]['dur']: L[l][e['tid']-20].append(e)
    print(f.split('/')[-1],'layer: loads by GPU 1/2/3 | ms from submit to a die\'s last | wait ms')
    tot=collections.Counter(); pred=0; w=0
    for l in sorted(L):
        n=[len(L[l][d]) for d in(1,2,3)]; t=[(L[l][d][-1]['ts']+L[l][d][-1]['dur']-sub[l]['ts'])/1e3 if n[d-1] else 0 for d in(1,2,3)]
        for d in range(3): tot[d]+=n[d]
        # all three ending together at the rates seen: total / sum of rates
        rate=sum(n[d]/t[d] for d in range(3) if t[d]); even=sum(n)/rate
        gain=min(waits[l]['dur']/1e3, max(t)-even); pred+=gain; w+=waits[l]['dur']/1e3
        if l in(0,1,5,10,15,20) or l>=22 and l%3==0: print('  %2d  %3d %3d %3d | %4.0f %4.0f %4.0f | even %4.0f | %4.0f'%(l,*n,*t,even,waits[l]['dur']/1e3))
    print('  total',dict(tot),'wait %.0f ms, saved if a layer\'s three ended together: %.0f ms'%(w,pred))
