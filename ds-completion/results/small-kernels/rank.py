#!/usr/bin/env python3
"""Die 0's kernels in a reply by their time per verify step: results/small-kernels/rank.py DIR/k_kernel_trace.csv SIZES STEPS    (the trace: results/verify-gemm/trace.sh;
SIZES: results/icache/sizes.py; STEPS: the reply's verify steps, from its stderr). Per kernel its five most frequent launch shapes: a median that is the
same for 2 tokens as for 6, and above the ~4.8 us that the smallest launch shows, is a kernel that waits"""
import csv,re,sys,collections,statistics as st
sz={}
for l in open(sys.argv[2]):
    b,n=l.rstrip('\n').split(' ',1); sz[n]=int(b)
name=lambda k:re.sub(r'^void ','',re.sub(r'\(.*','',k))
R=[]
for r in csv.DictReader(open(sys.argv[1])):
    if r['Agent_Id']!='1': continue
    R.append((int(r['Queue_Id']),int(r['Dispatch_Id']),name(r['Kernel_Name']),int(r['Start_Timestamp'])/1e3,int(r['End_Timestamp'])/1e3,
      int(r['Workgroup_Size_X'])*int(r['Workgroup_Size_Y'])*int(r['Workgroup_Size_Z']),tuple(int(r['Grid_Size_'+a]) for a in 'XYZ')))
t0=min(r[3] for r in R if r[2].startswith('gemv_head'))   # the prompt's end
R=[r for r in R if r[3]>t0]
steps=int(sys.argv[3])
by=collections.defaultdict(list)
for r in R: by[r[2]].append(r)
tot=sum(r[4]-r[3] for r in R)
print(f'all {tot/1e3/steps:.1f} ms a step, {len(R)/steps:.0f} launches')
print('ms/step  n/step  med_us  bytes  kernel            shapes (groups x size: n/step, median us)')
for k,v in sorted(by.items(),key=lambda kv:-sum(r[4]-r[3] for r in kv[1]))[:48]:
    s=collections.defaultdict(list)
    for r in v:
        g=1
        for x in r[6]: g*=x
        s[(g//r[5],r[5])].append(r[4]-r[3])
    top=sorted(s.items(),key=lambda kv:-len(kv[1]))[:5]
    print(f'{sum(r[4]-r[3] for r in v)/1e3/steps:6.3f} {len(v)/steps:6.1f} {st.median(r[4]-r[3] for r in v):7.1f} {sz.get(k,0):6d}  {k[:44]:44s}',
      '; '.join(f'{g}x{w}: {len(a)/steps:.0f}, {st.median(a):.1f}' for (g,w),a in top))
