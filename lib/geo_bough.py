"""Hand-placed boughs for the two perches, laid out in the bird's own view: (forward, left, up) metres from the resting eye.
.venv/bin/python lib/geo_bough.py -> build/geo/boughA|D_{wood,shoots}.npz"""
import numpy as np,sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from geo_poh import *; import film as F
TR=np.load(OUT+'../track.npz')
def eye_at(t): n=int(round(t*24-.5)); return TR['eye'][n,1],TR['H'][n,1]
def build(name,seed,hd,P,mains,clusters,singles=(),eye=None,first=None,dress=(),sit=()):
    """mains: polylines [(f,l,u,r)...]; clusters: (f,l,u, radius, n, flower share, main dir (f,l,u))"""
    rng=np.random.default_rng(seed); fw=np.array([np.cos(hd),np.sin(hd),0]); lf=np.array([-np.sin(hd),np.cos(hd),0]); up=np.array([0,0,1.]); W=lambda q: eye+np.asarray(q)[...,0:1]*fw+np.asarray(q)[...,1:2]*lf+np.asarray(q)[...,2:3]*up; V=lambda q: q[0]*fw+q[1]*lf+q[2]*up
    b=M(); nodes=[]; nr=[]; nz=Noise(seed)
    for m in mains:
        m=np.array(m,float); p,r=resample(W(m[:,:3]),m[:,3],.012); p=p+.004*np.stack([nz(p+k*3,14.) for k in range(3)],1)*np.clip(np.linalg.norm(p-P,axis=1)/.15,0,1)[:,None]*np.clip(np.linalg.norm(p-W(np.array([.505,-.70,-.0205])),axis=1)/.12,0,1)[:,None]; k=26 if r.max()>.009 else 12; th=np.arange(k)*2*np.pi/k; base=np.stack([np.cos(th),np.sin(th),0*th],1)[None]*.5+p[:,None]*22; ro=1+.06*nz(base,.8)+.012*nz(base,3.1); knob=1+.35*np.clip(nz(p*31,1.)-.9,0,1); b.add(*tube(p,r*knob,k,rough=ro),5,rng.random()); nodes.append(p); nr.append(r)
    A_=np.concatenate(nodes); pts,nor,kin,sc=[],[],[],[]
    for ic,c in enumerate(clusters):
        A=np.concatenate(nodes[:first[1]]) if first and ic<first[0] else A_
        f,l,u,R,n,fl,d=c; C=W(np.array([f,l,u])); D_=unit(V(d)); j=np.linalg.norm(A-C,axis=1).argmin(); E_=C-D_*R*.35; dd=np.linalg.norm(E_-A[j]); m1=A[j]*.66+E_*.34+rng.normal(0,.08,3)*dd; m2=A[j]*.3+E_*.7+rng.normal(0,.07,3)*dd; q,r=resample(np.stack([A[j],m1,m2,E_]),np.array([.0080,.0068,.0056,.0044])*(1+.4*(dd>.5)),.015); q=q+.0035*np.stack([nz(q+k*5,19.) for k in range(3)],1); b.add(*tube(q,r,10),5,rng.random())
        for h_ in np.arange(.16,dd-.10,.085):                    # side shoots, so that no twig is a bare stick
            k_=int(h_/.015); 
            if k_>=len(q)-1: break
            tn=unit(q[k_+1]-q[k_]); sd=unit(np.cross(tn,rng.normal(size=3))); nn=unit(sd+tn*.7+up*.35); s0=q[k_]-nn*.004; pts.append(s0); nor.append(nn); kin.append(0 if rng.random()<.62 else 1); sc.append(rng.uniform(.75,1.05))
        for i in range(n):
            e=unit(D_*.9+rng.normal(0,.62,3)); tip=C+e*R*rng.uniform(.55,1.05)*[1,1,.85]; nn=unit(e+up*.45+rng.normal(0,.18,3)); s0=tip-nn*.13; h=C-D_*R*rng.uniform(.05,.35); c1=s0-nn*np.linalg.norm(s0-h)*.55; tt=np.linspace(0,1,12)[:,None]; q=(1-tt)**2*h+2*tt*(1-tt)*c1+tt**2*s0; r=np.linspace(.0036,.0028,12); b.add(*tube(q,r,7),1,rng.random()); pts.append(s0); nor.append(nn); x=rng.random(); kin.append(1 if x<fl*.8 else 2 if x<fl*.93 else 3 if x<fl*1.05 else 0); sc.append(rng.uniform(.9,1.15))
    A=A_; S_=W(np.array(sit,float)) if len(sit) else np.zeros((0,3))
    for im in dress:                                             # side shoots along a perch, none where a bird sits
        q=nodes[im]; s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]); t=.25
        while t<s[-1]:
            j=np.searchsorted(s,t); t+=rng.uniform(.05,.13)
            if j>=len(q)-1 or (len(S_) and np.linalg.norm(S_-q[j],axis=1).min()<.11): continue
            tn=unit(q[j+1]-q[j]); sd=unit(np.cross(tn,rng.normal(size=3))); nn=unit(sd+tn*.8+up*.3); pts.append(q[j]-nn*.004); nor.append(nn); kin.append(0 if rng.random()<.75 else 1); sc.append(rng.uniform(.65,1.))
    for im in range(len(mains)):                                 # leaves over the open ends
        for q in (nodes[im][0],nodes[im][-1]):
            for _ in range(4): nn=unit(rng.normal(size=3)+up*.7); pts.append(q-nn*.02); nor.append(nn); kin.append(0 if rng.random()<.6 else 1); sc.append(rng.uniform(.8,1.1))
    for p,n,k in singles:
        n=unit(np.array(n,float)); s0=np.array(p,float)-n*.15; j=np.linalg.norm(A-s0,axis=1).argmin(); q,r=resample(np.stack([A[j],(A[j]+s0)/2-up*.02,s0]),np.array([.0045,.0036,.0030]),.012); b.add(*tube(q,r,7),1,.5); pts.append(s0); nor.append(n); kin.append(k); sc.append(1.05)
    b.save(name+'_wood'); n=len(pts); np.savez(OUT+name+'_shoots',p=np.array(pts,'f4'),n=np.array(nor,'f4'),k=np.array(kin,'i4'),spin=rng.uniform(0,6.28,n).astype('f4'),s=np.array(sc,'f4')); print(name,n)
if __name__=='__main__':
    e,_=eye_at(1.3); u0=(F.PA-e)[2]-.0075; d=F.PA-e; hd=F.D(-28); f0=d@np.array([np.cos(hd),np.sin(hd),0]); l0=d@np.array([-np.sin(hd),np.cos(hd),0])
    A=[[(f0-1.0,1.9,u0-.5,.024),(f0-.45,.9,u0-.17,.016),(f0-.06,.22,u0-.012,.0092),(f0,l0,u0,.0080),(f0+.05,-.22,u0+.012,.0074),(f0+.22,-.62,u0-.02,.0062),(f0+.50,-1.02,u0+.08,.0045)],[(f0-.45,.9,u0-.17,.012),(.15,.95,.25,.010),(.55,.85,.52,.007),(.95,.55,.66,.005)],[(f0+.12,-.42,u0-.0,.0055),(.42,-.55,-.30,.0045),(.75,-.60,-.42,.0035)],[(1.9,-4.0,-1.9,.016),(2.3,-2.95,-.80,.012),(2.62,-2.20,-.13,.0085),(2.75,-1.90,.0225,.0075),(2.87,-1.66,.14,.0055),(2.98,-1.45,.34,.0035)]]
    C=[(.62,.74,.42,.20,14,.6,(.3,-.4,-.3)),(.98,.46,.60,.17,11,.55,(.3,-.6,-.2)),(.42,.98,.16,.22,13,.5,(.5,-.2,.1)),(.58,-.84,-.06,.17,13,.65,(.3,-.2,.7)),(.80,-.62,-.36,.15,11,.6,(.3,.3,.5)),(.46,-.98,.22,.18,10,.5,(.2,-.1,.7)),(1.25,.95,-.42,.24,15,.5,(.2,-.2,.5)),(1.5,-1.25,.75,.24,14,.45,(-.1,.3,-.4)),(2.2,-2.75,-.60,.24,16,.6,(.2,-.2,.9)),(2.6,-2.45,-.34,.17,12,.6,(.1,-.4,.9)),(3.0,-1.38,.40,.10,5,.3,(.1,.3,.9))]
    build('boughA',4,hd,F.PA,A,C,eye=e)
    import json; PF=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/perches.json')); q=lambda k,dx=0,dy=0,dz=0: (PF[k][0]+dx,PF[k][1]+dy,PF[k][2]-.0075+dz)
    F_=[[(1.2,4.4,-2.0,.026),(1.6,2.9,-1.1,.020),(1.85,1.9,-.52,.0155),(*q(0),.0100),(*q(1),.0085),(2.2,.42,-.185,.0055),(2.3,.18,-.11,.0035)],[(1.4,-4.6,-2.2,.026),(1.9,-3.2,-1.38,.020),(2.2,-2.2,-.73,.0145),(*q(2),.0095),(*q(3),.0082),(2.36,-.86,-.365,.0055),(2.42,-.62,-.30,.0035)],[(2.0,4.6,-3.2,.028),(2.7,2.7,-2.0,.021),(3.1,1.7,-1.35,.017),(3.4,.95,-.86,.0130),(*q(6),.0096),(*q(5),.0084),(3.3,-.35,-.60,.0055),(3.3,-.7,-.42,.0035)],[(.8,-3.8,-1.5,.024),(1.2,-2.6,-.75,.018),(1.55,-1.8,-.34,.0130),(*q(7),.0094),(1.85,-.98,-.12,.0050),(1.95,-.78,-.04,.0032)]]
    C2=[(1.9,1.62,-.30,.17,13,.55,(.2,-.2,.8)),(2.28,.12,-.05,.09,6,.6,(.1,-.3,.8)),(2.15,-1.9,-.38,.17,14,.55,(.2,.2,.8)),(2.43,-.54,-.23,.09,7,.6,(.1,.3,.8)),(3.4,.75,-.72,.17,13,.55,(.1,-.2,.8)),(3.3,-.78,-.36,.12,8,.6,(.1,-.1,.9)),(1.5,-1.95,-.22,.16,13,.55,(.2,.1,.8)),(1.98,-.72,.02,.08,5,.5,(.1,.3,.7)),(2.3,1.25,-.62,.2,16,.6,(0,0,1)),(2.5,-1.2,-.72,.2,16,.6,(0,0,1))]
    build('boughF',4,hd,F.PA,A+F_,C+C2,eye=e,first=(len(C),len(A)),dress=range(len(A),len(A)+4),sit=PF)
    e,_=eye_at(26.2); d=F.PD-e; hd=F.D(-24); u0=d[2]-.0075; fv=np.array([np.cos(hd),np.sin(hd),0]); lv=np.array([-np.sin(hd),np.cos(hd),0]); f0=d@fv; l0=d@lv
    A=[[(f0-1.0,1.6,u0-.45,.020),(f0-.40,.75,u0-.15,.014),(f0-.05,.20,u0-.01,.0088),(f0,l0,u0,.0080),(f0+.05,-.20,u0+.0,.0074),(.27,-.47,-.075,.0068),(.505,-.70,-.0205,.0072),(.80,-.88,.02,.0058),(1.15,-.95,.02,.0036)],[(f0+.02,-.10,u0-.004,.0052),(.22,-.10,-.20,.0045),(.42,.02,-.19,.0036)],[(f0-.40,.75,u0-.15,.010),(.2,.70,.10,.008),(.6,.62,.30,.006)]]
    C=[(.46,.30,-.12,.13,13,.95,(.3,-.1,.8)),(.55,-.22,-.20,.13,13,.95,(.3,.1,.8)),(.72,.05,-.24,.15,14,.95,(.2,0,.8)),(.60,.62,.18,.17,14,.9,(.2,-.4,.3)),(.95,.55,.02,.18,15,.9,(.2,-.1,.7)),(1.25,.15,-.22,.20,18,.95,(.1,0,.9)),(1.05,-1.15,-.16,.17,14,.95,(.2,-.2,.8)),(.75,-.62,-.22,.13,11,.9,(.1,.0,.8)),(1.6,-.45,-.30,.22,18,.95,(.1,0,.9)),(1.7,.75,.10,.24,18,.9,(0,-.2,.7)),(1.9,-1.5,.05,.25,18,.9,(0,.2,.7)),(.50,-.95,.30,.16,10,.8,(.2,.1,-.2))]
    S=[]
    for t,off in ((28.1,0.),):
        q,H=eye_at(t); tip=q+H@np.array([.0455,off,-.021]); ax=unit(-H[:,0]*.55+np.array([0,0,1.])*.9+H[:,1]*.04); S.append((tip+H[:,0]*.016-H[:,1]*.016+H[:,2]*.012-ax*.018,ax,1)); S.append((tip+H[:,0]*.055-H[:,1]*.036-ax*.026,unit(ax-H[:,1]*.5),1))
    build('boughD',9,hd,F.PD,A,C,S,eye=e,dress=[])
