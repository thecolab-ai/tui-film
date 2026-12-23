"""The sea at Whangamatā as a height sheet: offshore swell, shoaling waves that follow the real shoreline, broken bores, run-up on the sand.
eval(t) -> z and foam for every vertex. Pure numpy, used by the renderer for each frame and by the sound for the surf."""
import numpy as np, os
GEO=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../build/geo/')
def bil(a,x0,y0,x,y,st=1.):
    u=np.clip((x-x0)/st,0,a.shape[1]-1.001); v=np.clip((y-y0)/st,0,a.shape[0]-1.001); i,j=v.astype(int),u.astype(int); f,g=v-i,u-j; return (a[i,j]*(1-g)+a[i,j+1]*g)*(1-f)+(a[i+1,j]*(1-g)+a[i+1,j+1]*g)*f
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def grow(a,b,st,far,r=1.045,cap=1e9):
    """dense a..b, then growing steps out to far on both sides"""
    c=[b]; s=st
    while c[-1]<far[1]: s=min(s*r,cap); c.append(c[-1]+s)
    d=[a]; s=st
    while d[-1]>far[0]: s=min(s*r,cap); d.append(d[-1]-s)
    return np.concatenate([d[:0:-1],np.arange(a,b,st),c])
class N1:                                     # smooth 1-D noise per integer wave index
    def __init__(s,seed): g=np.random.default_rng(seed); s.f=g.uniform(.003,.028,9); s.p=g.uniform(0,6.28,(4096,9))
    def __call__(s,x,n): n=np.asarray(n).astype(int)%4096; o=0; 
    def at(s,x,n): n=n.astype(int)%4096; return sum(np.sin(x*s.f[k]*6.28+s.p[n,k]) for k in range(9))/3.
class Sea:
    T=8.5
    def __init__(s,dense=.35,yr=(-210,170),xr=(20,150),far=60000):
        b=np.load(GEO+'bay.npz'); s.D0,s.Z0,s.x0,s.y0=b['D'],b['Z'],float(b['x0']),float(b['y0'])
        ln=np.load(GEO+'land_near.npz'); s.nz=ln
        s.xs=grow(xr[0],xr[1],dense,(-2500,far)); s.ys=grow(yr[0],yr[1],dense*1.3,(-far,far)); X,Y=np.meshgrid(s.xs,s.ys); s.shape=X.shape; s.X,s.Y=X.ravel(),Y.ravel()
        D=bil(s.D0,s.x0,s.y0,s.X,s.Y); ex=np.maximum(s.X-(s.x0+s.D0.shape[1]-2),0)+np.maximum(np.abs(s.Y+650)-1949,0); s.D=D+ex; s.sand=bil(s.Z0,s.x0,s.y0,s.X,s.Y)
        st=.4; n=ln['Z']; ins=(s.X>-70)&(s.X<110)&(s.Y>-325)&(s.Y<255); s.sand[ins]=bil(n,ln['xs'][0],ln['ys'][0],s.X[ins],s.Y[ins],st)
        dx=np.gradient(s.xs)[None]*np.ones((len(s.ys),1)); dy=np.gradient(s.ys)[:,None]*np.ones((1,len(s.xs))); s.sp=np.maximum(dx,dy).ravel()
        d=np.linspace(-20,3000,6041); dep=np.clip(.35+.030*np.clip(d,0,None),.35,14); tau=np.concatenate([[0],np.cumsum(np.diff(d)/np.sqrt(9.81*dep[1:]))]); s.tau=np.interp(s.D,d,tau-np.interp(0,d,tau)); s.dep=np.interp(s.D,d,dep)
        s.nn=N1(4); s.nb=N1(9); g=np.random.default_rng(8); k=40; lam=np.exp(g.uniform(np.log(4.),np.log(55.),k)); th=np.radians(205)+g.normal(0,.55,k); s.wk=np.stack([np.cos(th),np.sin(th)],1)*(6.283/lam)[:,None]; s.ww=np.sqrt(9.81*6.283/lam); s.wa=.0045*lam**.85*g.uniform(.4,1.2,k)*.55; s.wp=g.uniform(0,6.28,k); s.wl=lam
        s.keep=(s.D>-14)|(s.sand<1.2)
        i,j=np.meshgrid(np.arange(len(s.ys)-1),np.arange(len(s.xs)-1),indexing='ij'); m=len(s.xs); f=np.stack([i*m+j,i*m+j+1,(i+1)*m+j+1,(i+1)*m+j],-1).reshape(-1,4); q=((s.D>-16)&(s.sand<2.6)); s.f=f[q[f].any(1)]
    def sets(s,n): return .62+.38*np.sin(n*.9+1.)*np.sin(n*.37)      # waves come in sets
    def eval(s,t):
        D,Y=s.D,s.Y; z=np.zeros_like(D)
        for k in range(len(s.wl)):
            w=ss(.45,.2,s.sp/s.wl[k])*ss(5,60,D); m=w>0; z[m]+=w[m]*s.wa[k]*np.sin(s.X[m]*s.wk[k,0]+Y[m]*s.wk[k,1]-s.ww[k]*t+s.wp[k])
        wob=.55*np.sin(Y*.021+1.)+.35*np.sin(Y*.047+D*.01)+.2*np.sin(Y*.11+2.)+ss(8,30,D)*(.45*np.sin(Y*.013+D*.02+2.)+.22*np.sin(Y*.071-D*.03))
        P=(t+s.tau+wob*.9)/s.T; n=np.floor(P+.5); p=(P-n)*s.T             # seconds until (-) / since (+) the crest passed... p>0: crest already past this place
        A=np.maximum(.12,s.sets(n)*(1+.75*s.nn.at(Y,n))); H=.50*A*np.clip(s.dep/1.6,.3,1)**-.25*ss(420,60,D); Db=17+17*A+9*s.nb.at(Y*1.7,n); br=ss(Db+1.5,Db-3,D)      # broken inshore of Db
        c=np.sqrt(9.81*s.dep); x=-p*c                                       # metres ahead of the crest (towards the beach): x>0 ahead
        wid=np.interp(D,[0,20,60,300],[1.5,2.2,5.5,16]); front=np.where(x>0,np.exp(-(x/(wid*np.where(br>.5,.35,.62)))**2),1/np.cosh(np.clip(x/wid*.9,-30,30))**2); H=H*(1-.55*br*ss(Db,0,D)); fade=ss(-1,7,D)*(s.sp<wid*.6); z=z+H*(front-.18)*fade+.05*fade*br*front*np.sin(Y*3.1+x*2.3)*np.sin(Y*1.3-t*2)
        age=np.where(p>0,p,s.T+p); prev=n-(p<=0); Ap=np.maximum(.12,s.sets(prev)*(1+.75*s.nn.at(Y,prev))); Dbp=17+17*Ap+9*s.nb.at(Y*1.7,prev)      # the wave that last passed here
        foam=ss(Dbp+3,Dbp-3,D)*np.exp(-np.clip(age,0,9)/3.6)*ss(260,120,np.abs(D)*0+D); foam=np.maximum(foam,br*np.exp(-np.clip(x,0,9)/.5)*(x>0)); lip=ss(Db+7,Db+1,D)*np.exp(-((x+.2)/.5)**2)*ss(Db-3,Db,D); foam=np.maximum(foam,lip*.9)
        # run-up: each bore climbs the sand and drains back
        q=(t+wob*.9)/s.T; m0=np.floor(q); sea=z.copy(); film=np.full_like(z,-1.); edge=np.full_like(z,-99.)
        nr=(D<9)&(D>-15); Yn=Y[nr]; Dn=D[nr]; best=np.full(nr.sum(),-99.)
        for b in (0,1):
            m=m0[nr]-b; e=(q[nr]-m)*s.T; Am=np.maximum(.2,s.sets(m)*(1+.45*s.nn.at(Yn,m))); R=(2.0+4.4*Am)*(1+.16*np.sin(Yn*.33+m*2)+.07*np.sin(Yn*.9+m)+.04*np.sin(Yn*2.3+m*3)+.022*np.sin(Yn*5.3+m*5)); up=R*np.clip(1-((e-3.4)/3.4)**2,-.4,1)*(e>=0); best=np.maximum(best,up)
        d_=best+Dn; edge[nr]=d_; th=.028*np.clip(d_,0,2.5)**.7; sn=s.sand[nr]; fl=np.where(d_>0,sn+.001+th+.10*np.minimum(d_,.06),sn+.001+np.maximum(.22*d_,-.15)); sea[nr]=np.where(Dn<4,np.maximum(np.where(Dn<1,-9,sea[nr]*ss(1,4,Dn)+(1-ss(1,4,Dn))*(sn+.03)),fl),sea[nr])
        sea[D<=-15]=s.sand[D<=-15]-.3; f2=np.zeros_like(z); f2[nr]=0; foam=np.maximum(foam*ss(-6,1,D),f2)
        s.edge=np.where(D<9,np.clip(edge,-1,20),20.); return np.where(D>4,z,sea),np.clip(foam,0,1)
if __name__=='__main__':
    import time; S=Sea(); print(S.shape,len(S.f)); a=time.time(); z,f=S.eval(3.); print(time.time()-a,z.min(),z.max(),f.max(),np.isnan(z).any())
