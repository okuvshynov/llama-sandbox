# Step 390: a long context built in pieces on one engine, with rests of 20-50 s between them (until the hottest point is at 50 C),
# then one reply: a prompt of 116,000 tokens in one piece brings die 0 past 100 C and its clock down. Stops the engine at 101 C or a fallen clock.
#   results/indexer/staged.py BINARY OUT PIECES_FILE N_PIECES REPLY_TOKENS [ENGINE OPTIONS]
import glob,subprocess,sys,threading,time
exe,out,src,np,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
base=subprocess.run(['bash','-c','. scripts/fastest.sh; printf "%s\\0" "${FASTEST[@]:1}"'],capture_output=True,text=True,check=True).stdout.split('\0')[:-1]
rd=lambda p:open(p).read()
def lv(): return [next(l[0] for l in rd(f'/sys/class/drm/card{c}/device/pp_dpm_sclk').split('\n') if '*' in l) for c in range(4)]
T=[glob.glob(f'/sys/class/drm/card{c}/device/hwmon/hwmon*/temp2_input')[0] for c in range(4)]
def hot(): return [int(rd(t))//1000 for t in T]
if lv()!=['6']*4: sys.exit(f'clocks {lv()}')
p=subprocess.Popen([exe]+base+['--requests']+sys.argv[6:],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(out+'.err','w'))
peak=[0]*4; stop=[None]
def watch():
    while p.poll() is None:
        h=hot()
        for i in range(4): peak[i]=max(peak[i],h[i])
        if max(h)>=101 or lv()!=['6']*4: stop[0]=f'STOPPED: clocks {lv()} hottest {h}'; print(stop[0],flush=True); p.kill()
        time.sleep(1)
threading.Thread(target=watch,daemon=True).start()
def ask(text,n):
    b=text.encode(); p.stdin.write(b'gen n=%d bytes=%d\n'%(n,len(b))+b+b'\n'); p.stdin.flush(); toks=[]
    for l in p.stdout:
        l=l.decode().split()
        if l and l[0]=='tok': toks.append(l[1])
        if l and l[0]=='end': return dict(x.split('=') for x in l[1:]),toks
    sys.exit(stop[0] or 'the engine ended')
while p.stdout.readline().strip()!=b'ready':
    if p.poll() is not None: sys.exit('no start')
s=rd(src); k=len(s)//np; head='<｜begin▁of▁sentence｜><｜User｜>'; tot=0; t0=time.time()
def cut(i):  # before a space between two words: the tokens of the text before it do not change by what follows
    while not (s[i]==' ' and s[i-1].isalpha() and s[i+1].isalpha()): i+=1
    return i
for i in range(np):
    last=i==np-1; x=head+(s if last else s[:cut(k*(i+1))])+('\n\nSummarize what this is.<｜Assistant｜></think>' if last else '')
    r=time.time()
    while i and (time.time()-r<20 or max(hot())>50) and time.time()-r<50: time.sleep(1)
    e,toks=ask(x,n if last else 1); tot+=float(e['prompt_s'])
    print(f"{time.time()-t0:5.0f}s piece {i+1}: prompt {e['prompt_tokens']} kept {e['kept']} {float(e['prompt_s']):.1f}s gen {e['gen_tokens']} in {e['gen_s']}s, hottest {hot()}",flush=True)
import hashlib
print(f"prompts {tot:.1f}s; reply {len(toks)} tokens {len(toks)/float(e['gen_s']):.2f} t/s ids {hashlib.sha256(' '.join(toks).encode()).hexdigest()[:12]}; peak {peak}; clocks {lv()}",flush=True)
p.stdin.close(); p.wait()
