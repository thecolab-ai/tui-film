"""flash.py VIDEO [from_s]: photosensitivity check after WCAG 2.3.1. A flash = a rise and a fall (or the reverse) of 10% or more of full relative luminance with the darker side under 0.8.
Fails where more than 3 flashes in any second cover over a quarter of any window a third of the picture wide and high. Red flashes the same way, with R/(R+G+B)>=.8."""
import sys,subprocess,numpy as np
f=sys.argv[1]; s0=float(sys.argv[2]) if len(sys.argv)>2 else 0; W,H=96,54
v=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(s0),'-i',f,'-vf',f'scale={W}:{H}:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,'u1').reshape(-1,H,W,3)/255.; v=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
def count(L,th,ok):
    """half-flashes with time stamps, per pixel"""
    n=len(L); ref=L[0].copy(); d=np.zeros(L[0].shape,int); T=np.zeros(L.shape,bool); ext=L[0].copy()
    for i in range(1,n):
        up=(L[i]-ext>=th)&(d<=0)&ok(ext,L[i]); dn=(ext-L[i]>=th)&(d>=0)&ok(L[i],ext); T[i]=up|dn; d=np.where(up,1,np.where(dn,-1,d)); ext=np.where(up|dn,L[i],np.where(d>0,np.maximum(ext,L[i]),np.where(d<0,np.minimum(ext,L[i]),ext)))
    c=np.cumsum(T,0); return c-np.concatenate([np.zeros((24,)+c.shape[1:],int),c[:-24]]) if n>24 else c
def report(nm,C):
    w,h=W//3,H//3; bad=(C>6).astype(float); most=(C.reshape(len(C),-1).max(1)/2); I=np.pad(bad.cumsum(1).cumsum(2),((0,0),(1,0),(1,0))); A=(I[:,h:,w:]-I[:,:-h,w:]-I[:,h:,:-w]+I[:,:-h,:-w])/(w*h); a=A.reshape(len(C),-1).max(1); print(nm,'most flashes a second at any point %.1f'%most.max(),'at %.2f s;'%(s0+most.argmax()/24),'largest share of a window over 3 a second %.2f'%a.max(),'PASS' if a.max()<.25 else 'FAIL at %.2f s'%(s0+a.argmax()/24))
    q=C.reshape(len(C),-1)/2; print('  whole-picture mean flashes/s, by second:',' '.join('%.1f'%x for x in q.mean(1)[::24]))
L=v@[.2126,.7152,.0722]; report('light',count(L,.10,lambda lo,hi: lo<.8)); r=v[...,0]; sat=r/(v.sum(-1)+1e-6)>=.8; report('red',count(np.where(sat,np.maximum(0,(r-v[...,1]-v[...,2])*320),0),20,lambda lo,hi: True))
