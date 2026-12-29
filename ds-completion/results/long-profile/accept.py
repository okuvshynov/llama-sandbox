#!/usr/bin/env python3
"""accept.py OUT: the functions that run between sending a request and the engine's "prompt" line, over all requests of a replay.py --mode record run."""
import csv,subprocess,re,collections,sys
O=sys.argv[1]; W=[w for w in csv.DictReader(open(O+'/windows.tsv'),delimiter='\t') if w['phase']!='reply']
S=[(int(w['from_ns']),int(w['from_ns'])+int(float(w['to_prompt_line_ms'])*1e6),w) for w in W]
p=subprocess.run(['/usr/lib/linux-tools/5.15.0-217-generic/perf','script','-i',O+'/perf.data','--ns','-F','comm,tid,time,period,ip,sym,dso'],capture_output=True,text=True,errors='replace').stdout
R=re.compile(r'\s*(.+?)\s+(\d+)\s+(\d+)\.(\d+):\s+(\d+)\s+(?:\S+:\s+)?([0-9a-f]+)\s+(.*?)\s+\((.*?)\)\s*$')
c=collections.Counter(); th=collections.Counter()
for l in p.splitlines():
    m=R.match(l)
    if not m: continue
    ns=int(m[3])*10**9+int(m[4].ljust(9,'0'))
    if any(a<=ns<b for a,b,_ in S):
        c[(m[7].replace('(anonymous namespace)::','').split('(')[0][:90],m[8].split('/')[-1])]+=int(m[5]); th[(m[1],m[2])]+=int(m[5])
t=sum(c.values()); print('accept windows: %.1f s in all, %.1fe9 cycles'%(sum(b-a for a,b,_ in S)/1e9,t/1e9)); print(th.most_common(3))
for k,v in c.most_common(22): print('%5.1f%%  %s  [%s]'%(100*v/t,*k))
