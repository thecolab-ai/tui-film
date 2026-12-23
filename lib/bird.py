"""Tūī as numpy: feathers, wings posed by joint angles, feathered body, head, beak, feet.
Body frame: x forward, y left, z up, metres, origin mid-body. Attributes per vertex: col (rgb base), iri (sheen strength), uv (along, across)."""
import numpy as np
from pchip import PI
def unit(v): return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
def feather(L,W,asym=.5,back=.0,camber=.10,droop=.0,nu=11,nv=5,tip=.75,base=.35):
    """x base->tip, y across (leading edge +), z up."""
    u=np.linspace(0,1,nu); w=W*np.clip((base+(1-base)*np.minimum(u/.35,1)**.8),0,1)*np.sqrt(np.clip(1-np.clip((u-tip)/(1-tip),0,1)**2.2,0,1)); w[0]*=.35; q=np.linspace(0,1,nv); U,Q=np.meshgrid(u,q,indexing='ij'); y=(asym-Q)*w[:,None]+back*L*U**2; z=-camber*W*(2*np.abs(Q-asym))**2*(.4+.6*U)-droop*L*U**2; x=L*U+.10*W*np.abs(Q-asym)*0
    i,j=np.meshgrid(np.arange(nu-1),np.arange(nv-1),indexing='ij'); f=np.stack([i*nv+j,i*nv+j+1,(i+1)*nv+j+1,(i+1)*nv+j],-1).reshape(-1,4); return np.stack([x,y,z],-1).reshape(-1,3),f,np.stack([U,Q],-1).reshape(-1,2)
TEAL=(.003,.026,.034); BLUE=(.004,.014,.036); BRONZE=(.026,.016,.010); BLACK=(.008,.0085,.010); GREEN=(.007,.024,.019); BROWN=(.026,.016,.011)
class Wing:
    """One wing. pts(pose) gives all vertices for a pose; topology never changes. side +1 left, -1 right."""
    P=[.079,.083,.088,.094,.100,.105,.106,.101,.087,.060]; SS=[.076,.075,.074,.072,.070,.067,.063,.057,.050]
    def __init__(s,side,seed=0,scale=1.,broad=1.):
        s.side=side; g=np.random.default_rng(seed); s.F=[]; uv,f,col,iri,n=[],[],[],[],0; s.scale=scale
        def add(kind,k,L,W,asym,back,camber,droop,c,ir,layer,**kw):
            nonlocal n; v,ff,u=feather(L*(1+.25*(broad-1)*(kind in 'PS')),W*broad,asym,back,camber,droop,**kw); s.F.append((kind,k,v,layer,g.normal(0,.012),g.normal(0,.02))); f.append(ff+n); n+=len(v); uv.append(u); jit=g.uniform(.8,1.2); web=np.clip((.5-u[:,1])*4+.6,0,1)[:,None] if kind in('P','S') else 1.; cc=np.array(c)*jit; col.append(cc*web+np.array(BLACK)*(1-web) if kind in('P','S') else np.tile(cc,(len(v),1))); iri.append(ir*(web[:,0] if kind in('P','S') else np.ones(len(v))))
        for k,L in enumerate(s.P): add('P',k/9.,L,.0165-.004*k/9,.5-.27*k/9,-.05,.10,.02,TEAL if k<7 else BLUE,.75,0.,nu=14,nv=7,tip=.62+.1*k/9,base=.5)
        for k,L in enumerate(s.SS): add('S',k/8.,L,.0185,.42,-.03,.12,.03,TEAL,1.,0.,nu=12,nv=7,tip=.80,base=.5)
        for r,(m,L,W,c,ir) in enumerate(((26,.040,.0125,TEAL,.9),(32,.027,.0105,TEAL,.8),(38,.0185,.0085,BLUE,.6),(44,.0135,.0070,BLACK,.45))):
            for k in range(m): add('C%d'%r,(k+.5*(r%2))/m,L*(1-.25*abs(k/m-.5)),W,.46,-.02,.07,.03,c,ir,r+1.,nu=8,nv=5,tip=.45)
        for r,(m,L,W) in enumerate(((20,.034,.0135),(22,.020,.011))):
            for k in range(m): add('U%d'%r,(k+.4)/m,L,W,.46,-.02,-.06,-.02,(.012,.012,.013),.15,-r-1.,nu=7,nv=5,tip=.6)
        s.f=np.concatenate(f); s.uv=np.concatenate(uv); s.col=np.concatenate(col); s.iri=np.concatenate(iri); s.n=n
        s.start=np.cumsum([0]+[len(q[2]) for q in s.F])
    def pts(s,flap=0.,fold=0.,twist=0.,hand=0.,sweep=0.,bend=0.,root=(.022,.022,.012)):
        """flap: up angle of the arm; hand: extra up angle of the hand; twist: leading edge down; sweep: forward; fold 0 spread .. 1 closed; bend: tips lifted by the air. radians"""
        e=1-fold; mixa=lambda a,b: np.radians(a*e+b*fold); aH=mixa(-6,-112)+sweep*.4; aU=mixa(22,48)+sweep; aM=mixa(-8,-100)+sweep       # in-plane angle from the span axis, forward positive
        lh,lu,lm=.028,.040,.026; d2=lambda a: np.array([np.cos(a),np.sin(a)])
        O=np.zeros(2); E=O+lh*d2(aH); W=E+lu*d2(aU); T=W+lm*d2(aM)
        # local plane -> body: span axis sp, chord axis ch, normal nn; the arm bends at the wrist
        def basis(fl): sp=np.array([0,np.cos(fl),np.sin(fl)]); up=np.array([0,-np.sin(fl),np.cos(fl)]); ch=np.array([1.,0,0]); c,q=np.cos(twist),np.sin(twist); return sp,ch*c-up*q,up*c+ch*q
        B0,B1=basis(flap),basis(flap+hand); piv=None; r=np.array(root,float); out=np.empty((s.n,3)); W3=r+B0[0]*W[0]+B0[1]*W[1]
        def world(p2,z,w):
            a=r+B0[0]*p2[...,0:1]+B0[1]*p2[...,1:2]+B0[2]*z; b=W3+B1[0]*(p2[...,0:1]-W[0])+B1[1]*(p2[...,1:2]-W[1])+B1[2]*z; return a*(1-w)+b*w
        for i,(kind,k,v,layer,jr,ja) in enumerate(s.F):
            if kind=='P': b=W+(T-W)*(.08+.92*k); a=aM+np.radians((-66*(1-k)**.85+7*k)*e+(9+4*k)*fold); w=1.; roll=.10; zz=.0004*(9*(1-k))*-1
            elif kind=='S': b=W+(E-W)*(.02+.95*k); a=aU-np.radians((97+16*k)*e+(135+9*k)*fold); w=ss1(.25,.0,k)*.5; roll=.12; zz=(-.0035-.0003*9*k)*e+(-.0012+.0024*k)*fold
            else:
                r_=int(kind[1]); t=k*1.25; back=(.004,.010,.017,.023)[r_] if kind[0]=='C' else .004+.012*r_
                if t<.5: q=t/.5; b=T+(W-T)*q; a=aM+np.radians((4-70*q)*e+(11-2*q)*fold); w=1.
                elif t<1.: q=(t-.5)/.5; b=W+(E-W)*q; a=aU-np.radians((92+14*q)*e+(135+9*q)*fold); w=ss1(.3,.0,q)*.5
                else: q=(t-1.)/.25; b=E+(O-E)*q; a=aH-np.radians((78+10*q)*e+(-16)*fold); w=0.
                ld=d2(aU if t>.5 and t<1 else (aM if t<=.5 else aH)); per=np.array([-ld[1],ld[0]]); b=b+per*(back-.004)*(1 if kind[0]=='C' else .5); roll=.05; zz=(.0016+.0007*layer) if layer>0 else -.0030+.0014*layer
            if fold>.95 and kind[0]=='C' and (t<.5 or t>=1. or kind[1]=='3'): out[s.start[i]:s.start[i+1]]=(r+B0[0]*b[0]+B0[1]*b[1]-B0[2]*.012); continue      # tucked out of sight in the closed wing
            a=a+ja; c,q=np.cos(a),np.sin(a); sg=1.; x,y,z=v[:,0],v[:,1],v[:,2]; z=z+y*roll*(1 if layer>=0 else -1)+bend*x*x/.1+x*jr*(-.5 if layer>0 else .5); L_=x
            p=np.stack([b[0]+x*c-y*q*1.,b[1]+x*q+y*c],1); out[s.start[i]:s.start[i+1]]=world(p,(z+zz)[:,None],w)
        if s.side<0: out[:,1]*=-1
        return out*s.scale
def ss1(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
# ------------------------------------------------------------------ body
#        x      half-width half-height  zc
ST=np.array([[-.082,.006,.006,.000],[-.070,.015,.013,-.001],[-.045,.027,.026,-.003],[-.015,.035,.036,-.005],[.012,.0365,.0395,-.004],[.036,.0315,.034,.003],[.056,.0235,.0245,.015],[.070,.0195,.0205,.0245],[.084,.0188,.0190,.030],[.0955,.0155,.0150,.0315],[.1035,.0102,.0100,.0305],[.109,.0062,.0066,.029]])
_b=PI(ST[:,0],ST[:,1:]); X0,X1=ST[0,0],ST[-1,0]
def surf(x,th): w,h,c=_b(x).T; return np.stack([x,w*np.sin(th),c+h*np.cos(th)*(1+.0*np.cos(th))],-1)      # th 0 = back, pi = belly
EYE=np.array([.0885,.0172,.0338])
class Mesh:
    def __init__(s): s.v,s.f,s.uv,s.c,s.i,s.m,s.n=[],[],[],[],[],[],0
    def add(s,v,f,uv=None,c=BLACK,i=0.,m=0):
        s.v.append(v); s.f.append(np.asarray(f)+s.n); s.uv.append(np.zeros((len(v),2)) if uv is None else uv); s.c.append(np.broadcast_to(np.asarray(c,float),(len(v),3))); s.i.append(np.broadcast_to(np.asarray(i,float),(len(v),))); s.m.append(np.full(len(f),m)); s.n+=len(v)
    def out(s): return [np.concatenate(q) for q in (s.v,s.f,s.uv,s.c,s.i,s.m)]
def tube(p,r,k=6,flat=1.):
    p=np.asarray(p,float); r=np.broadcast_to(np.asarray(r,float),(len(p),)); t=unit(np.gradient(p,axis=0)); n=np.zeros_like(p); a=np.array([0,0,1.]) if abs(t[0,2])<.9 else np.array([1.,0,0]); n[0]=unit(np.cross(t[0],a))
    for i in range(1,len(p)): n[i]=unit(n[i-1]-t[i]*(n[i-1]@t[i]))
    b=np.cross(t,n); th=np.arange(k)*2*np.pi/k; v=p[:,None]+r[:,None,None]*(n[:,None]*np.cos(th)[None,:,None]+flat*b[:,None]*np.sin(th)[None,:,None]); i,j=np.meshgrid(np.arange(len(p)-1),np.arange(k),indexing='ij'); j2=(j+1)%k; f=np.stack([i*k+j,i*k+j2,(i+1)*k+j2,(i+1)*k+j],-1).reshape(-1,4); return v.reshape(-1,3),f
def beak(M,gape=0.,hi=True):
    """two mandibles, decurved; base at the front of the head. material 1 horn"""
    n,k=22,14 if hi else 8; u=np.linspace(0,1,n); L=.0345
    for up in (1,0):
        L_=L*(1. if up else .95); x=.1005+L_*u; droop=-.0118*u**1.9; zc=.0300+droop+(0 if up else -.0022*(1-u)**.8); w=.0060*(1-u)**.62+.00045; h=(.0064 if up else .0040)*(1-u)**.66+.00045; th=np.linspace(0,np.pi,k) if up else np.linspace(np.pi,2*np.pi,k); y=w[:,None]*np.cos(th)[None]; z=zc[:,None]+h[:,None]*np.sin(th)[None]*(1 if up else 1.)
        z=z-(gape*.0 if up else 0); P=np.stack([np.broadcast_to(x[:,None],y.shape),y,z],-1)
        a=gape*(.28 if up else -.72); c,s_=np.cos(a),np.sin(a); o=np.array([.1005,0,.029]); q=P-o; P=np.stack([q[...,0]*c-q[...,2]*s_,q[...,1],q[...,0]*s_+q[...,2]*c],-1)+o
        i,j=np.meshgrid(np.arange(n-1),np.arange(k-1),indexing='ij'); f=np.stack([i*k+j,i*k+j+1,(i+1)*k+j+1,(i+1)*k+j],-1).reshape(-1,4); M.add(P.reshape(-1,3),f if up else f,np.stack(np.meshgrid(u,np.linspace(0,1,k),indexing='ij'),-1).reshape(-1,2),(.012,.012,.014),0.,1)
        m=np.stack([P[:,0],(P[:,0]+P[:,-1])/2-np.array([0,0,.0006 if up else -.0006]),P[:,-1]],1); i,j=np.meshgrid(np.arange(n-1),np.arange(2),indexing='ij'); f=np.stack([i*3+j,(i+1)*3+j,(i+1)*3+j+1,i*3+j+1],-1).reshape(-1,4); M.add(m.reshape(-1,3),f,None,(.20,.13,.03),0.,1)
def foot(grip=1.,side=1,spread=1.,claw=1.,k=10):
    """Toes round a perch along y at the origin; tarsus rising. Returns list of (path, radius, material). x forward."""
    R=.0075; o=[]
    for a,L,xoff in ((.0,.024,0),(.42,.019,0),(-.40,.0195,0),(np.pi,.018,0)):
        a=a*spread if abs(a)<2 else a; seg=np.linspace(0,1,k); arc=seg*L/(R+.0025)*grip; r0=R+.0030; d=np.array([np.cos(a),np.sin(a)*1.,0]); fx=np.where(grip>.02,r0*np.sin(arc),seg*L); fz=r0*np.cos(arc)-r0 if grip>.02 else 0*seg; p=np.stack([d[0]*fx,d[1]*seg*L,fz],1); rad=np.interp(seg,[0,.12,.3,.38,.55,.62,.85,1],[.0027,.0024,.0019,.0023,.0017,.0021,.0016,.0017]); o.append((p,rad,2)); t=unit(p[-1]-p[-2]); t=np.array([t[0],t[1],t[2]]); dn=np.array([t[2]*np.sign(d[0]+1e-6),0,-abs(t[0])-.2]); cl=.0085 if a<2 else .0105; s=np.linspace(0,1,7)[:,None]; c=p[-1]+t*s*cl*.85+unit(dn)*s**2*cl*.62; o.append((c,np.linspace(.0016,.00018,7),1))
    return o
def scutes(M,p,r,m,k=12):
    """toe or leg with raised scales across the top"""
    s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); n=max(8,int(s[-1]/.00055)); u=np.linspace(0,s[-1],n); q=PI(s,p)(u); rr=np.interp(u,s,r); saw=(u/.0016)%1; rr=rr*(1+.10*(1-saw)**2-.05); v,f=tube(q,rr,k); M.add(v,f,np.stack([np.repeat(u/.0016,k),np.tile(np.arange(k)/k,n)],1),(.020,.019,.020),0.,m)
def body(seed=1,hi=True,collar=True,perched=False,tail=1.,tailspread=.35,puff=1.,tailw=1.):
    """Feathered body with tail, eyes, throat tufts and collar; beak and wings are separate. Returns Mesh and neck weights."""
    M=Mesh(); g=np.random.default_rng(seed); xs=np.linspace(X0,X1,60); th=np.linspace(0,2*np.pi,33)[:-1]; P=np.concatenate([surf(np.full(32,x),th) for x in xs]); ctr=np.stack([P[:,0],0*P[:,0],_b(P[:,0])[:,2]],1); P=ctr+(P-ctr)*.94; i,j=np.meshgrid(np.arange(59),np.arange(32),indexing='ij'); j2=(j+1)%32; M.add(P,np.stack([i*32+j,i*32+j2,(i+1)*32+j2,(i+1)*32+j],-1).reshape(-1,4),None,(.010,.012,.013),.2,0)
    # contour feathers, front to back so that they overlap like tiles
    n=11500 if hi else 2600; u=g.random(n*6); x=X0+.004+(X1-X0-.0055)*u; w,h,_=_b(x).T; keep=g.random(n*6)<(np.interp(x,[.04,.06,.09,.1],[.42,1.3,2.6,5.])*(w+h)/.076); x=x[keep][:n]; n=len(x); a=g.uniform(0,2*np.pi,n)
    p=surf(x,a); e=1e-4; tx=unit(surf(x-e,a)-surf(x+e,a)); ta=unit(surf(x,a+1e-3)-surf(x,a-1e-3)); nn=unit(np.cross(ta,tx)); c=np.cos(a); nn*=np.sign((nn*(p-np.stack([x,0*x,_b(x)[:,2]],1))).sum(1))[:,None]
    head=ss1(.058,.078,x); L=.0245*(1-head)+.0068*head; L=L*np.where(x<.05,1+.35*ss1(.0,-.06,x),1)*g.uniform(.8,1.2,n)*puff; L=np.where(x>.095,L*np.interp(x,[.095,.108],[.8,.38]),L); W=L*np.interp(x,[-.05,.03,.06],[.44,.34,.33])
    for k in range(n):
        v,f,uv=feather(L[k],W[k],.5,0,.12,.05,nu=7,nv=5,tip=.40,base=.5); tilt=.05+(.15 if hi else .09)*g.random()**1.5+.07*np.exp(-((x[k]-.043)/.012)**2)+(.10*(1-head[k]) if puff>1 else 0); d=unit(tx[k]*np.cos(tilt)+nn[k]*np.sin(tilt)+ta[k]*g.normal(0,.10)); y=unit(np.cross(nn[k],d)); z=np.cross(d,y); q=v[:,:1]*d+v[:,1:2]*y+v[:,2:]*z+p[k]
        up=c[k]
        if x[k]>.052: col,ir=((.006,.016,.018),g.uniform(.45,.8))
        elif up>.15 and x[k]<.045: col,ir=(BROWN,.22) if g.random()<.75 else (BRONZE,.4)
        elif up<-.1 and x[k]<-.005: col,ir=(np.array((.018,.012,.010))*g.uniform(.7,1.2),.12)
        else: col,ir=(np.array(GREEN if g.random()<.45 else BLUE)*.8,g.uniform(.25,.75))
        if x[k]<-.055 and up>0: col,ir=(TEAL,.9)
        M.add(q,f,uv,np.array(col)*g.uniform(.75,1.25),ir,0)
    # collar: fine white-shafted plumes curling forward on the sides and back of the neck
    for k in range((620 if hi else 90) if collar else 0):
        x_=g.uniform(.030,.066); a_=g.choice([-1,1])*g.uniform(.12,2.0); p0=surf(np.array([x_]),np.array([a_]))[0]; tb=unit(surf(np.array([x_-e]),np.array([a_]))[0]-p0); nr=unit(p0-np.array([x_,0,_b(x_)[2]])); s=np.linspace(0,1,8)[:,None]; ln=g.uniform(.010,.018); sd=unit(np.cross(nr,tb))*np.sign(a_)*-1; cv=p0+nr*.0012+tb*s*ln+nr*(.0022*np.sin(s*2.6))+sd*(s**2*ln*g.uniform(.15,.55)); v,f=tube(cv,np.linspace(.00022,.00009,8)*(1. if hi else 1.8),3); M.add(v,f,None,(.62,.66,.66),0.,3)
    # throat tufts (the "parson's bib"): two curled white pompoms
    for sd in (-1,1):
        o=surf(np.array([.0720]),np.array([np.pi-sd*.30]))[0]; dn=unit(np.array([.25,sd*.30,-1.])); o=o+dn*.0046
        for k in range(420 if hi else 60):
            d=unit(g.normal(size=3)); s=np.linspace(0,1,10)[:,None]; ln=g.uniform(.008,.013); ax=unit(np.cross(d,g.normal(size=3))); cu=g.uniform(2.6,5.2); t_=np.cross(ax,d); st=o-dn*.0035*g.random()+d*.0010; cv=st+ln*(d*np.sin(s*cu)/cu*1.35+t_*(1-np.cos(s*cu))/cu*1.1); v,f=tube(cv,np.linspace(.00028,.00012,10)*(1. if hi else 1.9),3); M.add(v,f,None,(.86,.87,.86),0.,3)
    # eyes
    for sd in (-1,1):
        q=EYE*[1,sd,1]+np.array([0,sd*.0012,0]); a_,b_=np.meshgrid(np.linspace(0,np.pi,13),np.linspace(0,2*np.pi,21)[:-1],indexing='ij'); n_=np.stack([np.sin(a_)*np.cos(b_),sd*np.cos(a_),np.sin(a_)*np.sin(b_)],-1).reshape(-1,3); i,j=np.meshgrid(np.arange(12),np.arange(20),indexing='ij'); j2=(j+1)%20; f=np.stack([i*20+j,i*20+j2,(i+1)*20+j2,(i+1)*20+j],-1).reshape(-1,4); M.add(q-np.array([0,sd*.0014,0])+n_*.0041,f,np.stack([np.repeat(np.linspace(0,1,13),20),np.zeros(260)],1),(.02,.01,.008),0.,4)
        cl=q+np.array([.0014,sd*.0024,.0019]); v2=cl+n_*.00042; M.add(v2,f,None,(1.,1.,1.),0.,5)
        rr=np.linspace(0,2*np.pi,17); ring=q+np.stack([np.cos(rr)*.0041,0*rr+sd*.0004,np.sin(rr)*.0040],1); v,f=tube(ring,.00055,6); M.add(v,f,None,(.012,.012,.013),0.,0)
    # tail
    for k in range(12):
        s_=(k-5.5)/5.5; v,f,uv=feather(.112*tail*(1-.08*abs(s_)),.0215*tailw,.5-.18*s_,.0,.10,.05,nu=12,nv=7,tip=.86,base=.45); an=s_*tailspread; c_,s__=np.cos(np.pi+an),np.sin(np.pi+an); q=np.stack([v[:,0]*c_-v[:,1]*s__,v[:,0]*s__+v[:,1]*c_,v[:,2]-.0009*abs(k-5.5)],1)+np.array([-.066,s_*.004,.004]); M.add(q,f,uv,np.array(TEAL)*.9,.8,0)
    return M
def neck_w(v): return ss1(.008,.070,v[:,0])
def turn_head(v,yaw=0.,pitch=0.,roll=0.,w=None):
    """rotate the head about the neck with a soft falloff"""
    w=neck_w(v) if w is None else w; o=np.array([.046,0,.014]); q=v-o; out=np.empty_like(v); a,b,c=yaw*w,-pitch*w,roll*w; x,y,z=q.T; y,z=y*np.cos(c)-z*np.sin(c),y*np.sin(c)+z*np.cos(c); x,z=x*np.cos(b)+z*np.sin(b),-x*np.sin(b)+z*np.cos(b); x,y=x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a); return np.stack([x,y,z],1)+o
def look_mat1(yaw,pitch,roll):
    cy,sy,cp,sp=np.cos(yaw),np.sin(yaw),np.cos(pitch),np.sin(pitch); f=np.array([cy*cp,sy*cp,sp]); l=np.array([-sy,cy,0]); u=np.cross(f,l); c,s=np.cos(roll),np.sin(roll); return np.stack([f,l*c+u*s,u*c-l*s],1)
def folded(w,sd):
    """closed wing laid over the flank, following the curve of the body"""
    P=w.pts(fold=1.,flap=-np.pi/2,root=(.027,0.,.016)); x,o,z=P[:,0],np.abs(P[:,1])*np.sign(P[:,1])*w.side,P[:,2]; a=.10; x,z=x*np.cos(a)+(z-.018)*np.sin(a),.018+(z-.018)*np.cos(a)-(x-.027)*np.sin(a)*.55
    q=np.clip(x,-.062,.09); wd,h,c=_b(q).T; k=ss1(-.05,-.16,x); s=wd*np.sqrt(np.clip(1-((z-c)/(h*1.12))**2,.05,1)); s=s*(1-k)+.006*k
    return np.stack([x,sd*(s+.0062+o*.8),z],1)
