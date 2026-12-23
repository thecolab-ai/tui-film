"""Pōhutukawa kit as numpy meshes: leaves, shoots, flower brushes, branch skeletons (space colonisation), whole trees.
.venv/bin/python lib/geo_poh.py  ->  build/geo/*.npz   (v verts, f quads (tri: last index repeated), uv per vertex, m material index, a per-vertex random/attr)"""
import numpy as np, os, sys
from scipy.spatial import cKDTree
OUT=os.path.join(os.path.dirname(__file__),'../build/geo/'); os.makedirs(OUT,exist_ok=True)
def unit(v): return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
class M:                                  # mesh accumulator
    def __init__(s): s.v,s.f,s.uv,s.m,s.a,s.n=[],[],[],[],[],0
    def add(s,v,f,uv,m,a=0.):
        s.v.append(v); s.f.append(f+s.n); s.uv.append(uv); s.m.append(np.full(len(f),m)); s.a.append(np.broadcast_to(np.asarray(a,float),(len(v),))); s.n+=len(v)
    def put(s,o,R=np.eye(3),t=0,k=1.,a=None):   # add another accumulator transformed
        v,f,uv,m,aa=o; s.v.append(v*k@R.T+t); s.f.append(f+s.n); s.uv.append(uv); s.m.append(m); s.a.append(aa if a is None else np.full(len(v),a)); s.n+=len(v)
    def out(s): return np.concatenate(s.v),np.concatenate(s.f),np.concatenate(s.uv),np.concatenate(s.m),np.concatenate(s.a)
    def save(s,n): v,f,uv,m,a=s.out(); np.savez(OUT+n,v=v.astype('f4'),f=f.astype('i4'),uv=uv.astype('f4'),m=m.astype('i4'),a=a.astype('f4')); print(n,len(v),len(f))
def basis(d,up=(0,0,1.),spin=0.):         # columns x=d, y=side, z=normal
    d=unit(np.asarray(d,float)); y=np.cross(np.asarray(up,float),d); y=y if np.linalg.norm(y)>1e-3 else np.array([0,1.,0]); y=unit(y); z=np.cross(d,y); c,s=np.cos(spin),np.sin(spin); return np.stack([d,y*c+z*s,z*c-y*s],1)
def tube(p,r,k=6,cap=True,v0=0.,rough=None,rng=None):
    p=np.asarray(p,float); r=np.broadcast_to(np.asarray(r,float),(len(p),)); t=unit(np.gradient(p,axis=0)); n=np.zeros_like(p); a=np.array([0,0,1.]) if abs(t[0,2])<.9 else np.array([1.,0,0]); n[0]=unit(np.cross(t[0],a))
    for i in range(1,len(p)): n[i]=unit(n[i-1]-t[i]*(n[i-1]@t[i]))
    b=np.cross(t,n); th=np.arange(k)*2*np.pi/k; rr=r[:,None]*(1 if rough is None else rough); v=p[:,None]+(n[:,None]*np.cos(th)[None,:,None]+b[:,None]*np.sin(th)[None,:,None])*np.broadcast_to(rr,(len(p),k))[...,None]
    i,j=np.meshgrid(np.arange(len(p)-1),np.arange(k),indexing='ij'); j2=(j+1)%k; f=np.stack([i*k+j,i*k+j2,(i+1)*k+j2,(i+1)*k+j],-1).reshape(-1,4)
    s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))])+v0; uv=np.stack(np.broadcast_arrays(np.arange(k)[None]/k,s[:,None]),-1).reshape(-1,2)
    return v.reshape(-1,3),f,uv
def leaf(L,W,curl,droop,rng,nu=9,nv=4,roll=.25):
    """Elliptic leaf along +x, upper side +z; edges rolled under."""
    u=np.linspace(0,1,nu); w=W/2*np.sin(np.pi*np.clip(u,0,1)**.86)**.72; w[0]=.06*W; w[-1]=.02*W; q=np.linspace(-1,1,nv*2+1); U,Q=np.meshgrid(u,q,indexing='ij')
    x=L*(.10+.90*U); y=w[:,None]*Q; z=-roll*W*np.abs(Q)**2.2*(w[:,None]/(W/2))+.10*W*np.abs(Q)*(w[:,None]/(W/2))+droop*L*(U-U**2*1.6)+curl*L*np.sin(U*3)*Q*.1
    x=np.concatenate([np.zeros((1,q.size)),x]); y=np.concatenate([.03*W*q[None],y]); z=np.concatenate([0*q[None],z]); n,m=x.shape; i,j=np.meshgrid(np.arange(n-1),np.arange(m-1),indexing='ij'); f=np.stack([i*m+j,(i+1)*m+j,(i+1)*m+j+1,i*m+j+1],-1).reshape(-1,4)
    return np.stack([x,y,z],-1).reshape(-1,3),f,np.stack([np.concatenate([[[0]*m],U]).reshape(n,m),np.concatenate([q[None],Q])*.5+.5],-1).reshape(-1,2)
# materials: 0 leaf 1 twig 2 stamen 3 anther 4 cup/bud 5 bark
def rot(ax,a): ax=unit(np.asarray(ax,float)); K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def flower(rng,open_=1.,nfl=13,hi=True,size=1.,thick=1.):
    """A brush: cymes of single flowers on a dome, stems up from the origin along +z. hi: tubes; else flat strips."""
    o=M(); R=.017*size; ga=np.pi*(3-5**.5)
    for i in range(nfl):
        c=1-(i+.5)/nfl*1.02; th=i*ga+rng.normal(0,.12); s=np.sqrt(max(0,1-c*c)); d=unit(np.array([s*np.cos(th),s*np.sin(th),c*.9+.12])); base=d*R*np.array([1.35,1.35,1])+np.array([0,0,.012]); B=basis(d,(.3,.2,.9))
        op=np.clip(open_+rng.normal(0,.12),0,1)
        if hi:
            o.add(*tube(np.array([[0,0,-.004],base*.5,base]),[.0016,.0016,.0018],5),1,.5)
            pr=np.array([0,.002,.006,.009,.0092]); rr=np.array([.0012,.0032,.0044,.0052,.0030])*size; o.add(*tube(base+d*pr[:,None]*size,rr,8),4,rng.random()); a8=np.arange(8)*np.pi/4; qv=base+d*.0082*size+(B[:,1]*np.cos(a8)[:,None]+B[:,2]*np.sin(a8)[:,None])*.0046*size; o.add(np.concatenate([qv,[base+d*.0066*size]]),np.array([[k,(k+1)%8,8,8] for k in range(8)]),np.zeros((9,2)),6,.5)
            for k in range(5):
                a=k*1.2566+.3; e=unit(B[:,1]*np.cos(a)+B[:,2]*np.sin(a)); p=base+d*.0085*size+e*.0045*size; o.add(*tube(np.stack([p,p+d*.0022+e*.0016,p+d*.0042+e*.0018]),[.0020,.0017,.0004],4),4,rng.random())
        ns=int((31 if hi else 6)*(1 if op>.25 else .5)); top=base+d*.0088*size
        for k in range(ns):
            a=k*2*np.pi/ns*1.0+rng.normal(0,.12); e=B[:,1]*np.cos(a)+B[:,2]*np.sin(a); sp=(.10+.62*op)*(rng.random()**.6)+.04; Ls=(.012+.0235*op)*rng.uniform(.82,1.12)*size; d0=unit(d+e*sp*.5); d1=unit(d+e*sp*1.3+np.array([0,0,.05])+rng.normal(0,.26 if thick==1. else .10,3)); t=np.linspace(0,1,8 if hi else 3)[:,None]; p=top+e*.0036*size+Ls*(d0*t+(d1-d0)*t*t*.5)
            if op<.35: p=top+e*.0036*size*(1-t)+d*Ls*t*.55+e*np.sin(t*np.pi)*.003
            r=(.00026*thick if hi else .0007)*size; ra=rng.random()
            if hi: o.add(*tube(p,np.interp(np.linspace(0,1,len(p)),[0,.2,.8,1],[r*1.25,r,r*.85,r*.6]),5 if thick==1. else 3),2,ra); q=p[-1]; o.add(*tube(np.stack([q-d1*.0003,q+d1*.0002,q+d1*.0009]),[.00016,.00036,.00016],5 if thick==1. else 3),3,ra)
            else:
                w=np.cross(d1,rng.normal(size=3)); w=unit(w)*r; v=np.concatenate([p-w,p+w]); f=np.array([[0,1,4,3],[1,2,5,4]]); o.add(v,f,np.stack([np.tile([.3,.6,1],2),np.tile([0,.5,1],2)],1),2,ra); q=p[-1]; o.add(np.stack([q-w*1.1,q+w*1.1,q+w+d1*.0022,q-w+d1*.0022]),np.array([[0,1,2,3]]),np.zeros((4,2)),3,ra)
        if hi: t=np.linspace(0,1,5)[:,None]; d1=unit(d+rng.normal(0,.12,3)); o.add(*tube(top+d*.001+d1*t*.040*op*size+.002,.00036,3),2,.2)
    return o
def shoot(rng,kind,hi=True,thick=1.):
    """Leafy shoot along +z from the origin, 9-20 cm. kind: leaf, flower, bud, spent."""
    o=M(); L=rng.uniform(.10,.17); bend=rng.normal(0,.10,2); t=np.linspace(0,1,7)[:,None]; ax=np.concatenate([bend[None]*t**2*L*1.5,L*t],1); np_=int(rng.integers(5,8)); phase=rng.random()*3
    if hi: o.add(*tube(ax,np.linspace(.0030,.0017,7),6),1,rng.random())
    for i in range(np_):
        u=.16+.84*(i+.3)/np_; p=np.array([np.interp(u,t[:,0],ax[:,k]) for k in range(3)]); d=unit(np.array([bend[0]*3*u,bend[1]*3*u,1.])); size=np.interp(i/(np_-1),[0,.35,.75,1],[.72,1,.95,.42 if kind=='leaf' else .85])
        for s in (0,1):
            if rng.random()<.07: continue
            a=phase+(i%2)*np.pi/2+s*np.pi+rng.normal(0,.18); e=np.array([np.cos(a),np.sin(a),0]); el=np.interp(i/(np_-1),[0,1],[.15,.72 if kind=='leaf' else .38])+rng.normal(0,.14); dd=unit(e*np.cos(el)+d*np.sin(el)); L1=rng.uniform(.054,.078)*size; W1=L1*rng.uniform(.40,.50)
            v,f,uv=leaf(L1,W1,rng.normal(0,.5),rng.normal(.02,.12),rng,*((9,3) if hi else (2,1)),roll=rng.uniform(.10,.30)); B=basis(dd,d,rng.normal(0,.22)); o.add(v@B.T+p+e*.002,f,uv,0,rng.random())
    tip=ax[-1]; d=unit(ax[-1]-ax[-2])
    if kind!='leaf':
        op={'flower':1.,'half':.62,'bud':.05,'spent':1.}[kind]; F=flower(rng,op,int(rng.integers(11,16)) if hi else 9,hi,1.,thick).out(); B=basis(d,(0,1,.1)); R=np.stack([B[:,1],B[:,2],B[:,0]],1); o.put(F,R,tip)
    return o
# ------------------------------------------------------------------ branch skeleton
def colonise(root,att,step=.22,kill=.42,infl=2.4,trunk=(),grav=.0,rng=None,itmax=400):
    P=[np.array(root,float)]; par=[-1]
    for q in trunk:                                              # given trunk polyline(s): list of point lists growing from the root
        last=0
        for k in q: P.append(np.array(k,float)); par.append(last); last=len(P)-1
    att=att.copy(); alive=np.ones(len(att),bool); used={}
    for it in range(itmax):
        A=np.array(P); d,i=cKDTree(A).query(att[alive]); idx=np.where(alive)[0]; alive[idx[d<kill]]=False; m=(d<infl*(1 if it>20 else 3))&(d>=kill)
        if not m.any(): break
        i=i[m]; dirs=unit(att[idx[m]]-A[i]); D=np.zeros_like(A); np.add.at(D,i,dirs); ks=np.unique(i); new=0
        for k in ks:
            if used.get(k,0)>2: continue
            v=unit(D[k])+rng.normal(0,.28,3)+np.array([0,0,grav]); q=A[k]+unit(v)*step; P.append(q); par.append(k); used[k]=used.get(k,0)+1; new+=1
        if not new: break
    return np.array(P),np.array(par)
def limbs(P,par,r0,e=2.35):
    """Radii by the pipe rule, then chains (thickest child continues)."""
    n=len(P); ch=[[] for _ in range(n)]
    for i in range(1,n): ch[par[i]].append(i)
    R=np.zeros(n)
    for i in range(n-1,-1,-1): R[i]=r0 if not ch[i] else (sum(R[c]**e for c in ch[i])+ (r0*.35)**e)**(1/e)
    C=[]; st=[(0,None)]
    while st:
        i,p=st.pop(); c=[p,i] if p is not None else [i]
        while ch[i]:
            k=sorted(ch[i],key=lambda q:-R[q]); [st.append((q,i)) for q in k[1:]]; i=k[0]; c.append(i)
        C.append(c)
    return R,C
def resample(p,r,ds):
    s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); n=max(3,int(s[-1]/ds)+1); u=np.linspace(0,s[-1],n)
    from scipy.interpolate import PchipInterpolator as I
    return I(s+np.arange(len(s))*1e-9,p)(u),np.interp(u,s,r)
class Noise:
    def __init__(s,seed): g=np.random.default_rng(seed); s.w=g.normal(size=(24,3)); s.ph=g.uniform(0,6.28,24)
    def __call__(s,p,f): return np.sin(p*f@s.w.T+s.ph).mean(-1)*2
def tree(seed,rx,ry,h,trunks,lod_near=True,nclump=46,flower_p=.45,skirt=.25,name='t'):
    rng=np.random.default_rng(seed); nz=Noise(seed)
    # clumps on a dome with a broken outline
    C=[]; k=0
    while len(C)<nclump and k<30000:
        k+=1; a=rng.uniform(0,2*np.pi); c=rng.uniform(-.18,1)**1.; s=np.sqrt(max(0,1-c*c)); rr=rng.uniform(.78,1.10)*(1+.22*np.sin(2*a+seed)+.12*np.sin(5*a+seed*2)); p=np.array([rx*s*np.cos(a)*rr,ry*s*np.sin(a)*rr,h*skirt+h*(1-skirt)*max(c,-.12)*rng.uniform(.82,1.08)]); q=rng.uniform(.75,1.5)*(.8+.05*rx)
        if all(np.linalg.norm((p-x[0])*[1,1,1.3])>.52*(q+x[1]) for x in C): C.append((p,q))
    pts=[];nor=[]
    for p,q in C:
        n=int(520*q*q); d=unit(rng.normal(size=(n,3))+[0,0,.55]); d=d[d[:,2]>-.35]; out=unit(p-np.array([0,0,h*.35])); r=q*(rng.uniform(.62,1.06,len(d)))*(1+.25*nz(d*2+p,1.)); x=p+d*r[:,None]*[1.05,1.05,.80]; pts.append(x); nor.append(unit(d+out*.5+[0,0,.45]+rng.normal(0,.25,(len(d),3))))
    pts,nor=np.concatenate(pts),np.concatenate(nor); keep=pts[:,2]>1.5; pts,nor=pts[keep],nor[keep]
    att=np.concatenate([p+unit(rng.normal(size=(38,3)))*q*rng.uniform(.2,.8,(38,1))*[1.05,1.05,.7] for p,q in C]); P,par=colonise((0,0,-.3),att,rng=rng,trunk=trunks,infl=2.8); R,L=limbs(P,par,.0100,2.12); q_=np.clip((R-.035)/.09,0,1); R=R*(1+.85*q_*q_*(3-2*q_)); 
    # connect each shoot to the skeleton with a thin twig
    d,i=cKDTree(P).query(pts); ok=d<1.1; pts,nor,i,d=pts[ok],nor[ok],i[ok],d[ok]
    b=M()
    for c in L:
        p=P[c]; r=R[c].copy(); 
        if len(c)<2: continue
        if len(c)>2: r[0]=r[1]
        p,r=resample(p,r,np.clip(R[c].max()*.9,.05,.16)); big=r.max(); kk=6 if big<.03 else 10 if big<.09 else 22
        th=np.arange(kk)*2*np.pi/kk; ro=None
        if kk>6: base=np.stack([np.cos(th),np.sin(th),0*th],1)[None]*1.2+p[:,None]*[1.2,1.2,1.]; ro=1+.13*nz(base,1.3)+.06*nz(base,4.); ro=ro*(1+.22*np.exp(-np.maximum(p[:,2:3],0)/.35)*np.abs(np.sin(th*2.5+seed))[None]*(p[:,2:3]<1.2)) 
        b.add(*tube(p,r,kk,rough=ro),5,rng.random())
    sel=np.arange(len(pts)); S=pts-nor*.13
    key=np.floor(S/.34).astype(int); _,g=np.unique(key,axis=0,return_inverse=True); g=g.ravel(); cnt=np.bincount(g); H=np.stack([np.bincount(g,S[:,k])/cnt for k in range(3)],1); Nm=unit(np.stack([np.bincount(g,nor[:,k])/cnt for k in range(3)],1)); H=H-Nm*.13+rng.normal(0,.03,H.shape); _,hj=cKDTree(P).query(H)
    for q,j,c in zip(H,hj,cnt):
        d_=np.linalg.norm(q-P[j]); mid=(q+P[j])/2+rng.normal(0,.12*d_,3); p,r=resample(np.stack([P[j],mid,q]),np.array([.0095,.0075,.0055]),.06); b.add(*tube(p,r,5),5,rng.random())
    for s0,j in zip(S,g):
        q=H[j]; mid=(s0+q)/2+rng.normal(0,.02,3); p=np.stack([q,mid,s0]); b.add(*tube(p,[.0048,.0038,.0030],4),1,rng.random())
    b.save(name+'_wood')
    kinds=np.full(len(pts),0); hot=nz(pts,.8)*1.1+.55*nor[:,2]+rng.normal(0,.35,len(pts)); thr=np.quantile(hot,1-flower_p); kinds[hot>thr]=1; u=rng.random(len(pts)); kinds[(kinds==1)&(u<.14)]=2; kinds[(kinds==0)&(u<.05)]=3
    np.savez(OUT+name+'_shoots',p=S.astype('f4'),n=nor.astype('f4'),k=kinds.astype('i4'),spin=rng.uniform(0,6.28,len(S)).astype('f4'),s=rng.uniform(.85,1.2,len(S)).astype('f4'),P=P,par=par,R=R); print(name,'shoots',len(S),'nodes',len(P))
    return S,nor,kinds,rng
if __name__=='__main__':
    rng=np.random.default_rng(11); lo={}
    for k,n in (('leaf',6),('flower',7),('half',3),('bud',3)):
        for j in range(n): shoot(np.random.default_rng([j,n,7]),k,True,2.1).save(f'shootT_{k}{j}'); shoot(rng,k).save(f'shoot_{k}{j}'); lo.setdefault(k,[]).append(shoot(rng,k,False).out())
    for j in range(2): flower(rng,1.,13).save(f'flower{j}')
    T=[('tA',3,6.2,5.4,8.6,[[(.1,.1,.3),(.35,.1,.9),(.9,.3,1.6),(1.6,.5,2.3),(2.4,.7,3.1)],[(-.15,.1,.3),(-.5,.35,1.),(-1.1,.8,1.9),(-1.9,1.2,2.9)],[(0,-.2,.4),(-.2,-.8,1.1),(-.3,-1.5,2.1),(-.1,-2.1,3.2)]],84,.45),
       ('tB',7,4.6,4.2,6.6,[[(.1,0,.4),(.5,.2,1.2),(.9,.6,2.2)],[(-.2,-.1,.4),(-.7,-.4,1.2),(-1.2,-.6,2.2)]],54,.27),
       ('tC',9,5.6,4.4,7.4,[[(.2,0,.35),(.8,.1,.9),(1.7,.1,1.4),(2.6,.2,2.1),(3.2,.3,3.)],[(-.1,.2,.4),(-.3,.8,1.2),(-.4,1.3,2.3)],[(-.1,-.2,.4),(-.6,-.7,1.3),(-1.2,-1.1,2.4)]],68,.37)]
    for nm,sd,rx,ry,h,tr,nc,fp in T:
        S,N,K,r=tree(sd,rx,ry,h,tr,nclump=nc,flower_p=fp,name=nm)
        o=M()                                                    # far version: everything in one mesh
        for p,n,k in zip(S,N,K): q=lo[['leaf','flower','half','bud'][k]]; B=basis(n,(0,1,.1),r.uniform(0,6.28)); o.put(q[r.integers(len(q))],np.stack([B[:,1],B[:,2],B[:,0]],1),p,r.uniform(.95,1.3))
        o.save(nm+'_far')
