"""fireworks alone on a night-blue ground, through the film's tone curve: fwtest.py OUT.jpg cols scale t,t,t"""
import sys,numpy as np,cv2; sys.path.insert(0,'lib'); import fw,fwdraw as F
from multiprocessing import Pool
T=dict(np.load('build/track.npz')); LU=np.load('build/agx.npz') 
def one(a):
    import post; t,sc=a; w,h=1920*sc//100,1080*sc//100; n=int(t*24); e,H,fv=T['eye'][n,1],T['H'][n,1],T['fov'][n,1]; c=F.spark_layer(t,e,H,fv,w,h); q=F.smoke_layer(t,e,H,fv,w,h); b=np.full((h,w,3),(.004,.006,.013),'f4')
    if q: b=b*(1-q[1][...,None]*.5)+q[0]*.30
    c=b+c; o=c
    for s,k in ((w/700,.10),(w/160,.05),(w/40,.028),(w/12,.016)): o=o+k*cv2.GaussianBlur(np.minimum(c,30),(0,0),s)
    x=post.tone(np.ascontiguousarray(o.astype('f4')),post.LUT,post.LO,post.HI); x=(np.clip(x,0,1)*255).astype('u1')[...,::-1].copy(); cv2.putText(x,f'{t:.2f}',(8,20),0,.6,(200,200,200),1); return x
if __name__=='__main__':
    o,co,sc,ts=sys.argv[1:]; co=int(co); 
    with Pool(12) as P: I=P.map(one,[(float(t),int(sc)) for t in ts.split(',')],chunksize=1)
    while len(I)%co: I.append(I[0]*0)
    cv2.imwrite(o,np.vstack([np.hstack(I[k:k+co]) for k in range(0,len(I),co)]),[1,92])
