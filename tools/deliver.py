"""deliver.py VIDEO : the finished file by numbers: length, how it gets dark, darkest frame before the first burst, the join at 48.2 s, frozen frames, light behind the end card"""
import subprocess,numpy as np,sys
def rd(f,w,h,ss=0): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(ss),'-i',f,'-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,'u1').reshape(-1,h,w,3).astype('f4')
f=sys.argv[1]; v=rd(f,192,108); m=v.mean((1,2,3)); n=len(v); print(f,n,'frames',round(n/24,3),'s')
t=lambda i:i/24
k=[i for i in range(int(48*24),int(51.9*24))]
print('dusk to first burst (out s): '+' '.join(f'{t(i):.2f}:{m[i]:.0f}' for i in k[::4])); lo=min(k,key=lambda i:m[i]); print('darkest before the burst %.1f at %.2f s; under 14 for %d frames, median pixel there %.0f'%(m[lo],t(lo),sum(m[i]<14 for i in k),np.median(v[lo])))
d=np.abs(np.diff(v,axis=0)).mean((1,2,3)); j=int(round(1180.5-0))  # join lies where source 1181 starts
b=int(round((1181-23.5)));print('join: frame change around source 1181 (output frame',b,'):',np.round(d[b-5:b+5],2))
e=[i for i in range(int(47*24),n-1)]; q=min(e,key=lambda i:d[i]); print('least change between two frames of the ending %.3f at %.2f s; frames with none: %d'%(d[q],t(q),sum(d[i]<1e-3 for i in e)))
print('card means by half second: '+' '.join(f'{t(i):.1f}:{m[i]:.0f}' for i in range(int(63*24),n,12)))
