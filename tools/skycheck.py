"""sky only: does the smoke or the glow pulse from frame to frame? Median of each 32 px block (sparks are too thin to move a median), second difference in time. skycheck.py VIDEO [VIDEO]"""
import subprocess,numpy as np,sys
def grab(v):
    p=subprocess.Popen(['ffmpeg','-v','error','-ss','50.0','-i',v,'-vf','crop=1600:576:160:0','-f','rawvideo','-pix_fmt','gray','-'],stdout=subprocess.PIPE); o=[]
    while True:
        b=p.stdout.read(1600*576)
        if len(b)<1600*576: break
        a=np.frombuffer(b,'u1').reshape(18,32,50,32).transpose(0,2,1,3).reshape(18,50,-1); o.append(np.median(a[...,::3],-1))
    return np.array(o,'f4')
BR=[51.75,54.15,54.57,56.40,56.78,58.50,60.45,60.90,61.38,66.10,68.95]
for v in sys.argv[1:]:
    M=grab(v); d=np.abs(M[1:-1]-(M[:-2]+M[2:])/2); t=50.0+np.arange(1,len(M)-1)/24; near=np.array([min(abs(x-b) for b in BR)<.17 or 63.2<x<64.6 or x>72.1 for x in t]); q=d.reshape(len(d),-1)
    print(v); print('  away from the breaks: median block %.2f, 99%% %.2f, largest %.1f'%(np.median(q[~near]),np.percentile(q[~near],99),q[~near].max()))
    w=q.max(1).copy(); w[near]=0; k=np.argsort(-w)[:8]; print('  largest at',' '.join(f'{t[i]:.2f}s:{w[i]:.1f}@{int(q[i].argmax()%50)*32+176},{int(q[i].argmax()//50)*32+16}' for i in k))
