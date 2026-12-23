"""Signs of a Kiwi Christmas at the beach: tents under the trees, a tinny on the sand, towels on a line, fairy lights, beach cricket, a surfboard."""
from bl import *
import film_consts as FC, bird as B, sea as SEA
PERCH={'A':FC.PA,'F':FC.PA,'D':FC.PD}
_l=np.load(GEO+'land_near.npz'); gz=lambda x,y: float(SEA.bil(_l['Z'],float(_l['xs'][0]),float(_l['ys'][0]),np.array(float(x)),np.array(float(y)),.4))
TENTS=[(11.5,-76.,.35,'dome',(.02,.09,.12),1.),(8.2,-84.5,.1,'ridge',(.42,.36,.25),1.),(12.6,-93.,-.35,'dome',(.32,.055,.02),1.12),(4.,-66.,.8,'dome',(.05,.12,.05),1.)]
BOAT=(27.8,-90.,1.95); LINE=((14.4,-81.),(14.9,-88.4)); WICKET=(33.2,-69.5); BOARD=(24.6,-79.5)
def clear(x,y,kind):
    k=np.ones(len(x),bool)
    for q in TENTS: k&=np.hypot(x-q[0],y-q[1])>2.3
    k&=np.hypot(x-BOAT[0],y-BOAT[1])>2.; k&=~((abs(x-14.6)<1.)&(y<-80)&(y>-89.4)); return k
def simple(name,col,rough=.6,**k): m,g=mat(name); finish(g,g.bsdf(Base_Color=col,Roughness=rough,**k)); return m
class Acc:
    def __init__(s): s.v,s.f,s.uv,s.m,s.n=[],[],[],[],0
    def add(s,v,f,m=0,uv=None): v=np.asarray(v,float); s.v.append(v); s.f.append(np.asarray(f)+s.n); s.uv.append(np.zeros((len(v),2)) if uv is None else uv); s.m.append(np.full(len(f),m)); s.n+=len(v)
    def tube(s,p,r,m=0,k=8,cap=True):
        v,f=B.tube(p,r,k); n=len(v); s.add(np.concatenate([v,[np.asarray(p[0],float)],[np.asarray(p[-1],float)]]),np.concatenate([f]+([[[i,(i+1)%k,n,n] for i in range(k)],[[n-k+i,n-k+(i+1)%k,n+1,n+1] for i in range(k)]] if cap else [])),m)
    def box(s,c,d,m=0,R=None):
        q=np.array([[x,y,z] for x in(-1,1) for y in(-1,1) for z in(-1,1)],float)*np.array(d)/2; q=q if R is None else q@R.T; s.add(q+np.array(c),[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]],m)
    def grid(s,P,m=0,uv=None,wrap=False):
        h,w=P.shape[:2]; i,j=np.meshgrid(np.arange(h-1),np.arange(w-(0 if wrap else 1)),indexing='ij'); j2=(j+1)%w; U=np.stack(np.meshgrid(np.linspace(0,1,h),np.linspace(0,1,w),indexing='ij'),-1).reshape(-1,2); s.add(P.reshape(-1,3),np.stack([i*w+j,i*w+j2,(i+1)*w+j2,(i+1)*w+j],-1).reshape(-1,4),m,U)
    def out(s,name,mats,c,loc=(0,0,0),rot=0.,tilt=(0,0),smooth=True,scale=1.):
        o=mesh(name,np.concatenate(s.v),np.concatenate(s.f),np.concatenate(s.uv),np.concatenate(s.m),mats,smooth=smooth,c=c); o.location=loc; o.rotation_euler=(tilt[0],tilt[1],rot); o.scale=(scale,)*3; return o
def cloth_mat(name,col,glow=0.,stripe=None):
    m,g=mat(name); u,v,_=g.xyz(g.uv()); p=g.n('ShaderNodeTexCoord',3); n=g.noise(p,3.5,5,.6); wv=g.noise(p,700.,2); c=g.mix(n*.5,col,g.vm('SCALE',col,sc=.72)) if stripe is None else stripe(g,u,v); b=g.bump(n*.03+wv*.0006,1.,.7); sh=g.mixs(.30,g.bsdf(Base_Color=c,Roughness=.8,Sheen_Weight=.2,Normal=b),g.n('ShaderNodeBsdfTranslucent',0,{},Color=c,Normal=b))
    if glow: z=g.xyz(g.n('ShaderNodeTexCoord',0))[2]; sh=g.add(sh,g.n('ShaderNodeEmission',0,{},Color=(1.,.50,.19),Strength=g.ss(1.,.1,z)*glow))
    finish(g,sh); return m
def tent(kind,col,glow,i):
    A=Acc(); g=np.random.default_rng(i)
    if kind=='dome':
        a=np.linspace(0,2*np.pi,49)[:-1]; ph=np.linspace(0,np.pi/2,20); r=1.35*(1-.075*np.abs(np.sin(2*a+.785))**.7*0+.09*np.abs(np.cos(2*a))); P=np.array([[[r[j]*np.cos(p)**.62*np.cos(a[j]),r[j]*np.cos(p)**.62*np.sin(a[j]),1.18*np.sin(p)**.92-.028*np.sin(2*p)*abs(np.sin(2*a[j]))] for j in range(48)] for p in ph]); A.grid(P,0,wrap=True)
        for k in range(4): a0=np.pi/4+k*np.pi/2-.785+0.; q=np.array([[1.35*1.09*np.cos(p)**.62*np.cos(a0),1.35*1.09*np.cos(p)**.62*np.sin(a0),1.18*np.sin(p)**.92+.012] for p in ph]); A.tube(q,.0065,1)
        d=np.linspace(0,np.pi,15); A.tube(np.stack([1.40+.0*d-.30*np.sin(d)**2*.9,-.42*np.cos(d),.06+.78*np.sin(d)],1),.011,2)
        for k in range(4): a0=k*np.pi/2+.4; A.tube(np.array([[1.2*np.cos(a0),1.2*np.sin(a0),.62],[2.05*np.cos(a0),2.05*np.sin(a0),.0]]),.0018,1)
    else:
        n,m=17,25; L=3.3; P=np.empty((n,m,3)); 
        for i_ in range(n):
            for j in range(m): s=(j/(m-1)*2-1); y=1.25*s; z=1.75*(1-abs(s))+.0; sag=.07*np.sin(np.pi*i_/(n-1))*(1-abs(s))+.10*np.sin(np.pi*abs(s))*.55; P[i_,j]=(L*(i_/(n-1)-.5),y,z*(1)-sag)
        A.grid(P,0)
        for sx in (-1,1): A.add([[sx*L/2,-1.22,.0],[sx*L/2,1.22,.0],[sx*L/2,.0,1.72]],[[0,1,2,2]],0); A.tube(np.array([[sx*(L/2+.02),0,0],[sx*(L/2+.02),0,1.86]]),.017,1); A.tube(np.array([[sx*(L/2),0,1.78],[sx*(L/2+1.5),.0,0.]]),.0035,1)
        for k in range(5): 
            for sy in (-1,1): x=L*(k/4-.5); A.tube(np.array([[x,sy*1.18,.09],[x,sy*1.75,0]]),.0028,1)
    return A,[cloth_mat(f'tent{i}',col,glow),simple(f'pole{i}',(.35,.36,.37),.35,Metallic=.8),simple(f'zip{i}',(.02,.02,.022),.6)]
def boat(c):
    A=Acc(); L=3.7; xs=np.linspace(0,1,34); prof=[]
    for x in xs:
        b=.72*(1-np.clip((x-.42)/.58,0,1)**2.3)+.012; sh=.50+.20*np.clip((x-.45)/.55,0,1)**2; k=.0+.42*np.clip((x-.74)/.26,0,1)**2; ch=.80*b; zc=.15+.16*np.clip((x-.5)/.5,0,1)**1.5+k*.35
        half=[(0,k),(ch*.5,k+(zc-k)*.55),(ch,zc),(b*.93,(zc+sh)/2),(b,sh)]; prof.append([(L*(x-.5),-y,z) for y,z in half[::-1]]+[(L*(x-.5),y,z) for y,z in half[1:]])
    P=np.array(prof); A.grid(P,0); Q=P.copy(); Q[:,:,1]*=.975; Q[:,:,2]+=.012; A.grid(Q[:,::-1],1); A.tube(P[:,0],.017,0); A.tube(P[:,-1],.017,0); s=P[0]; A.add(s,[[0,1,7,8],[1,2,6,7],[2,3,5,6],[3,4,4,5]],0)
    for x,w in ((-.95,1.28),(-.05,1.34),(.75,1.12)): A.box((x,0,.36),(.27,w,.022),0); A.box((x,0,.19),(.05,w*.7,.33),0)
    A.box((-1.93,0,.66),(.24,.23,.30),2); A.box((-1.93,0,.86),(.30,.26,.13),2); A.tube(np.array([[-1.93,0,.55],[-1.97,0,-.02]]),.045,2); A.box((-1.99,0,-.02),(.30,.03,.12),2); A.tube(np.array([[-1.80,0,.80],[-1.35,.12,.84]]),.016,2)
    for sd in (-1,1): A.tube(np.array([[-1.15,sd*.32,.41],[1.05,sd*.24,.43]]),.019,3); A.box((1.22,sd*.235,.43),(.44,.12,.012),3)
    m,g=mat('ally'); p=g.n('ShaderNodeTexCoord',3); n=g.noise(p,5.,5,.7); sc=g.noise(g.vm('MULTIPLY',p,(2.,30.,30.)),3.,4); zz=g.xyz(p)[2]; wear=g.ss(.56,.66,g.noise(p,9.,6,.75)); pc=g.mix(g.ss(.40,.415,zz),(.030,.085,.10),(.50,.49,.44)); pc=g.mix(g.ss(.27,.265,zz),pc,(.16,.035,.025)); pc=g.mix(wear*.8,pc,(.24,.23,.21)); pc=g.mix(sc*.35,pc,(.10,.09,.08)); finish(g,g.bsdf(Base_Color=pc,Roughness=.55,Normal=g.bump(sc*.4+n*.8,.004,.5)))
    x,y,r=BOAT; A.out('boat',[m,m,simple('motor',(.03,.032,.036),.35),simple('oar',(.42,.27,.13),.5)],c,(x,y,gz(x,y)-.03),r,(.10,-.03),smooth=False)
def towels(c):
    (x0,y0),(x1,y1)=LINE; z0,z1=gz(x0,y0),gz(x1,y1); A=Acc()
    for x,y,z in ((x0,y0,z0),(x1,y1,z1)): A.tube(np.array([[x,y,z-.3],[x+.02,y,z+1.95]]),.028,0,10)
    t=np.linspace(0,1,40)[:,None]; a,b=np.array([x0,y0,z0+1.9]),np.array([x1,y1,z1+1.9]); rope=a+(b-a)*t-np.array([0,0,1])*.16*4*t*(1-t); A.tube(rope,.004,1)
    A.out('posts',[simple('manuka',(.16,.115,.08),.9),simple('rope',(.55,.52,.42),.9)],c)
    def st(cs,n,vert=True): return lambda g,u,v: g.ramp(g.math('FRACT',(u if vert else v)*n),sum([[(k/len(cs)+(1e-3 if k else 0),q),((k+1)/len(cs),q)] for k,q in enumerate(cs)],[]))
    S_=[st([(.70,.68,.62),(.02,.16,.30)],5),st([(.60,.07,.05),(.72,.68,.6),(.60,.07,.05),(.02,.10,.20)],2),st([(.75,.45,.06),(.74,.70,.62)],7,False),st([(.03,.24,.22),(.70,.70,.64),(.75,.30,.08)],3)]
    s.T=[]
    for i,(u,w,h) in enumerate(((.10,.78,1.28),(.31,.72,1.22),(.53,.80,1.36),(.76,.74,1.2))): s.T.append((moving_cloth(f'towel{i}',c,cloth_mat(f'tw{i}',(.5,.5,.5),0.,S_[i])),u,w,h,a,b,i))
def moving_cloth(n,c,m):
    A=Acc(); A.grid(np.zeros((28,18,3)),0); return A.out(n,[m],c)
class s: T=[]
def frame(n):
    t=n/24.
    for o,u,w,h,a,b,i in s.T:
        v=np.linspace(0,1,28)[:,None]; q=np.linspace(-.5,.5,18)[None]; L=np.linalg.norm(b-a); d=(b-a)/L; uu=u+q*w/L; top=a+(b-a)*uu[...,None]-np.array([0,0,1])*(.16*4*uu*(1-uu))[...,None]; nrm=np.array([-d[1],d[0],0]); g=.55+.45*np.sin(t*.8+i); sw=(.16*g*v**1.3*np.sin(1.9*t+i*1.3+q*2.2)+.05*v*np.sin(4.1*t-6*v+i+q*5)+.07*v*g+.012*np.sin(q*26+i)*v); P=top+nrm*sw[...,None]-np.array([0,0,1])*(v*h*(1-.02*g))[...,None]; o.data.vertices.foreach_set('co',P.reshape(-1,3).astype('f4').ravel()); o.data.update()
def lights(c,pts,name='fairy'):
    """a string of small warm bulbs through the given points"""
    A=Acc(); g=np.random.default_rng(8); P=[]
    for a,b in zip(pts[:-1],pts[1:]):
        a,b=np.array(a,float),np.array(b,float); n=max(4,int(np.linalg.norm(b-a)/.07)); t=np.linspace(0,1,n)[:,None]; sag=.10*np.linalg.norm(b-a); q=a+(b-a)*t-np.array([0,0,1])*sag*4*t*(1-t)*.6; A.tube(q,.0016,0,4,False); P.append(q[::3])
    P=np.concatenate(P)
    for q in P:
        r=.0095; th=np.linspace(0,np.pi,6); a=np.linspace(0,2*np.pi,8)[:-1]; A.add(np.array([[r*np.sin(x)*np.cos(y),r*np.sin(x)*np.sin(y),1.4*r*np.cos(x)] for x in th for y in a])+q-[0,0,.016],[[i*7+j,i*7+(j+1)%7,(i+1)*7+(j+1)%7,(i+1)*7+j] for i in range(5) for j in range(7)],1)
    m,g_=mat('bulb'); g_.haze=False; g_.surface(g_.n('ShaderNodeEmission',0,{},Color=(1.,.58,.22),Strength=9.)); m.cycles.emission_sampling='NONE'; A.out(name,[simple('wire',(.01,.02,.012),.6),m],c)
def cricket(c):
    x,y=WICKET; z=gz(x,y); A=Acc(); w=simple('stump',(.62,.44,.23),.55)
    for k in (-1,0,1): A.tube(np.array([[x+.105*k,y+.02*k,z-.1],[x+.105*k+.01*k,y+.02*k+.015,z+.69+.004*k]]),.0165,0,12)
    A.tube(np.array([[x-.115,y,z+.698],[x+.0,y+.015,z+.70]]),.008,0); 
    t=np.array([1.,.35,0]); t/=np.linalg.norm(t); q=np.array([-t[1],t[0],0]); o=np.array([x+.55,y+.75,gz(x+.55,y+.75)]); u=np.linspace(0,1,16); P=np.array([[o+t*(.56*k)+q*(.054*a_)+np.array([0,0,.030+.022*(1-a_*a_)*(b_>0)*np.sin(np.pi*min(1,k*1.3+.2))-.026*(b_<0)]) for a_,b_ in ((-1,1),(-.5,1),(0,1),(.5,1),(1,1),(1,-1),(0,-1),(-1,-1))] for k in u]); A.grid(P,0,wrap=True); A.tube(np.array([o+t*.55+[0,0,.03],o+t*.86+[0,0,.045]]),.0165,1,10)
    A.out('wicket',[w,simple('grip',(.02,.07,.16),.7)],c); b=np.array([x-.9,y-.5,gz(x-.9,y-.5)+.028]); th=np.linspace(0,np.pi,16); a=np.linspace(0,2*np.pi,25)[:-1]; A=Acc(); A.grid(np.array([[[.033*np.sin(i)*np.cos(j),.033*np.sin(i)*np.sin(j),.033*np.cos(i)] for j in a] for i in th]),0,wrap=True); A.out('ball',[simple('tennis',(.50,.60,.06),.9,Sheen_Weight=.5)],c,tuple(b))
def board(c):
    x,y=BOARD; u=np.linspace(0,1,40); A=Acc(); W=lambda k: .27*(np.sin(np.pi*np.clip(k,.0,1)**.85)**.55)+.003; P=np.array([[[W(k)*np.cos(a),.032*np.sin(a)*min(1,8*k*(1-k)+.15)+.12*(k-.4)**2*1.6,2.35*k] for a in np.linspace(0,2*np.pi,25)[:-1]] for k in u]); A.grid(P,0,wrap=True); m,g=mat('board'); p=g.n('ShaderNodeTexCoord',3); xx,_,zz=g.xyz(p); c1=g.mix(g.ss(.012,.010,xx.abs()),(.74,.70,.60),(.10,.05,.03)); c1=g.mix(g.ss(.10,.09,(zz-1.5).abs()),c1,(.02,.22,.30)); finish(g,g.bsdf(Base_Color=c1,Roughness=.25,Coat_Weight=.4)); A.out('board',[m],c,(x,y,gz(x,y)-.35),1.9,(.10,-.06))
def build(c,shot,M_):
    if shot in 'ADF': return
    glow=dict(B=.9,C=.8,E=.25)[shot]
    for i,(x,y,r,k,col,sc) in enumerate(TENTS):
        if i in (0,1,2): continue
        A,m=tent(k,col,glow*(.9 if i%2==0 else .5),i); A.out(f'tent{i}',m,c,(x,y,gz(x,y)-.03),r,scale=sc)
    z=gz
    lights(c,[(2.+.28*np.cos(a*1.)*1.25,-71.+.28*np.sin(a)*1.25,z(2,-71)+.25+a*.085) for a in np.arange(0,22,.45)],'f3')
