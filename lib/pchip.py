import numpy as np
class PI:
    """monotone cubic interpolation, numpy only"""
    def __init__(s,x,y):
        s.x=np.asarray(x,float); y=np.asarray(y,float); s.one=y.ndim==1; s.y=y[:,None] if s.one else y; h=np.diff(s.x)[:,None]; d=np.diff(s.y,axis=0)/h; n=len(s.x); m=np.zeros_like(s.y)
        if n==2: m[:]=d[0]
        else:
            w1=2*h[1:]+h[:-1]; w2=h[1:]+2*h[:-1]; ok=d[:-1]*d[1:]>0; a=np.where(ok,d[:-1],1.); b=np.where(ok,d[1:],1.); m[1:-1]=np.where(ok,(w1+w2)/(w1/a+w2/b),0.)
            def end(h0,h1,d0,d1): q=((2*h0+h1)*d0-h0*d1)/(h0+h1); q=np.where(q*d0<=0,0.,q); return np.where((d0*d1<0)&(abs(q)>3*abs(d0)),3*d0,q)
            m[0]=end(h[0],h[1],d[0],d[1]); m[-1]=end(h[-1],h[-2],d[-1],d[-2])
        s.m=m
    def __call__(s,q):
        q=np.asarray(q,float); sh=q.shape; q=np.clip(q.ravel(),s.x[0],s.x[-1]); i=np.clip(np.searchsorted(s.x,q,'right')-1,0,len(s.x)-2); h=(s.x[i+1]-s.x[i]); t=((q-s.x[i])/h)[:,None]; h=h[:,None]; o=(1+2*t)*(1-t)**2*s.y[i]+t*(1-t)**2*h*s.m[i]+t*t*(3-2*t)*s.y[i+1]+t*t*(t-1)*h*s.m[i+1]; return o[:,0].reshape(sh) if s.one else o.reshape(sh+(-1,))
