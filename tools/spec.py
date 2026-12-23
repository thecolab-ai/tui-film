import subprocess,numpy as np,sys,cv2
from scipy.signal import stft
from PIL import Image,ImageDraw
def load(f,sr=48000): r=subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(sr),'-f','f32le','-'],capture_output=True).stdout; return np.frombuffer(r,'f4')
for f in sys.argv[2:]:
    x=load(f); print(f,len(x)/48000,abs(x).max()); f_,t,Z=stft(x,48000,nperseg=1024,noverlap=512); S=20*np.log10(abs(Z[:256])+1e-6); fl=np.median(S,1,keepdims=True); S=np.clip((S-fl+2)/45,0,1)[::-1]
    pps=60; W=int(len(x)/48000*pps); im=cv2.resize(S,(W,200)); rows=[]; w=30*pps
    for k in range(0,W,w): r=np.zeros((222,w)); q=im[:,k:k+w]; r[:200,:q.shape[1]]=q; rows.append(r)
    I=Image.fromarray((np.vstack(rows)*255).astype('u1')); D=ImageDraw.Draw(I)
    for n in range(len(rows)):
        for s in range(30): D.text((s*pps+2,n*222+204),str(n*30+s),fill=255)
        for h in (2,4,6,8,10): D.text((0,n*222+200-h*1000/12000*200),str(h)+'k',fill=200)
    I.save(sys.argv[1]+f.split('/')[-1].replace('.mp3','.png'))
