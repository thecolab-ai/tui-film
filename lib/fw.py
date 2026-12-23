"""The fireworks: one baked list of shells. The picture draws the sparks and smoke from it, Blender takes its lamps from it, the sound takes its bangs from it.
Units: metres, film seconds (the clock of lib/film.py). Light: scene-linear, already at the night exposure. No scipy, no Blender in here."""
import numpy as np
HD=np.radians(-26.8); FW=np.array([np.cos(HD),np.sin(HD),0]); LF=np.array([-np.sin(HD),np.cos(HD),0]); UP=np.array([0,0,1.])
EYE=np.array([5.886,-1.592,8.38]); DIST=640.; BARGE=np.array([EYE[0],EYE[1],0])+FW*DIST       # well out in the bay, left of Hauturu
WIND=-LF*4.2+FW*.7+UP*.5                                                                       # a light air from the left
C_=lambda *a: np.array(a,'f4')
CRIM=C_(1.,.026,.046); GOLD=C_(1.,.50,.105); AMB=C_(1.,.385,.062); WHITE=C_(1.,.86,.66); BLUE=C_(.05,.42,1.); SKY=C_(.16,.58,1.); SILV=C_(.86,.93,1.); PINK=C_(1.,.22,.30)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
# t break; x right of the barge line; z height; R reach; n stars; life s; tau how long a trail glows; vt how fast it falls; k how hard it brakes; a: trail light, b: head light
S=[
 dict(t=52.75,x=0,  z=193,R=158,n=280,life=2.1,tau=.40,tl=.95,vt=27.0,k=13,trail=CRIM,head=CRIM,tip=GOLD,a=0.95,b=10.0,jit=0.12,seed=11,rise=1.55,kind='pohutukawa'),
 dict(t=55.15,x=-112,z=186,R=126,n=140,life=2.4,tau=1.2,vt=46.0,k=13,trail=AMB,head=GOLD,tip=GOLD,a=1.28,b=4.6,jit=0.19,seed=22,rise=1.75,kind='willow'),
 dict(t=55.57,x=122, z=208,R=118,n=129,life=2.4,tau=1.2,vt=46.0,k=13,trail=AMB,head=GOLD,tip=GOLD,a=1.28,b=4.6,jit=0.19,seed=23,rise=1.80,kind='willow'),
 dict(t=57.40,x=-168,z=172,R=116,n=236,life=1.7,tau=.15,vt=24.0,k=12,trail=SILV,head=SILV,tip=PINK,a=0.95,b=12.0,jit=0.11,seed=31,rise=1.60,kind='peony'),
 dict(t=57.78,x=150, z=228,R=88,n=210,life=1.7,tau=.15,vt=20.0,k=12,trail=SILV,head=SILV,tip=PINK,a=0.95,b=12.0,jit=0.11,seed=32,rise=1.60,kind='peony'),
 dict(t=59.50,x=6,  z=198,R=156,n=251,life=2.1,tau=.34,tl=.75,vt=26.0,k=13,trail=BLUE,head=SKY,tip=SILV,a=1.10,b=8.5,jit=0.11,seed=41,rise=1.85,kind='blue'),
 dict(t=61.45,x=-205,z=172,R=120,n=175,life=1.9,tau=.40,tl=.90,vt=27.0,k=12,trail=CRIM,head=CRIM,tip=GOLD,a=1.04,b=10.0,jit=0.12,seed=51,rise=1.55,kind='pohutukawa'),
 dict(t=61.90,x=212,z=182,R=122,n=175,life=1.9,tau=.34,tl=.70,vt=26.0,k=12,trail=BLUE,head=SKY,tip=SILV,a=1.10,b=8.5,jit=0.12,seed=52,rise=1.60,kind='blue'),
 dict(t=62.38,x=0,  z=224,R=228,n=392,life=5.0,tau=2.2,vt=37.0,k=14,trail=AMB,head=GOLD,tip=WHITE,a=1.23,b=5.6,jit=0.16,seed=61,rise=2.1,kind='crown'),
 # behind the end card, out at the edges and quiet: the night goes on
 dict(t=67.10,x=-338,z=162,R=104,n=110,life=2.6,tau=1.3,vt=42.0,k=13,trail=AMB,head=GOLD,tip=GOLD,a=1.45,b=5.6,jit=.18,seed=71,rise=1.7,kind='willow'),
 dict(t=69.95,x=336,z=174,R=108,n=110,life=2.6,tau=1.3,vt=42.0,k=13,trail=AMB,head=GOLD,tip=GOLD,a=1.45,b=5.6,jit=.18,seed=72,rise=1.7,kind='willow'),
]
STROKE=dict(pohutukawa=.19,willow=.24,peony=.055,blue=.18,crown=.28)                           # seconds of path a star still glows white behind it
HOT=dict(pohutukawa=(1.10,.055),willow=(2.3,.38),peony=(2.0,.42),blue=(1.15,.05),crown=(2.3,.38))                    # how bright that stroke is, and how white: colour washes out in the tone curve when it is too bright
for i,s in enumerate(S): s['i']=i; s['stroke']=STROKE[s['kind']]; s['hot']=HOT[s['kind']]; s['C']=BARGE-LF*s['x']+UP*s['z']
# low comets from the barge under the finale: t lift-off; lean from upright in degrees; L how far it carries
FAN=[dict(t0=t0,t=t0+.05*abs(i-(n-1)/2),lean=(i-(n-1)/2)*w,L=L*(1-.10*abs(i-(n-1)/2)/((n-1)/2)),x=(i-(n-1)/2)*6.,seed=300+int(t0*10)+i) for t0,n,w,L in ((61.62,5,14.,126.),(62.60,7,11.5,152.)) for i in range(n)]
def fan(t,sh=.8/24):
    """their sparks: thick white-gold strokes that slow, bend over and crumble"""
    P,C,Z=[],[],[]
    for q in FAN:
        a=t-q['t']
        if not 0<a<2.6: continue
        g=np.random.default_rng(q['seed']); lf=1.25*g.uniform(.88,1.1); th=np.radians(q['lean']+g.normal(0,1.6)); L=q['L']*g.uniform(.92,1.06); K=170; e=np.linspace(max(0,a-1.25),min(a,lf),K); r=L*(1-np.exp(-2.1*e))/.93; f=16.*(e-.8*(1-np.exp(-e/.8))); old=a-e; tab=g.random((997,4)); j=(e*330).astype(int)%997
        p=BARGE+UP*3.-LF*(q['x']+r*np.sin(th))[:,None]+UP*(r*np.cos(th)-f)[:,None]+(tab[j,:3]-.5)*(3.2*np.sqrt(old))[:,None]+WIND*(old*.5)[:,None]-UP*(old*old*2.4)[:,None]; fr=np.exp(-old/.17); w=(.30*np.exp(-old/.50)*(np.sin(t*41+tab[j,3]*80)>-.2)+2.3*fr)*np.abs(np.gradient(r))*(1-ss(.80*lf,lf,e))*(1-ss(lf*.9,lf+.55,a))*(.5+tab[j,3]); hot=np.exp(-old/.12)[:,None]
        P.append(p); C.append((GOLD*(1-.60*hot)+WHITE*.60*hot)*(w*1.05)[:,None]); Z.append(.52+.62*fr)
    return P,C,Z
_m={}
def stars(s):
    if s['i'] in _m: return _m[s['i']]
    g=np.random.default_rng(s['seed']); n=s['n']; d=g.normal(size=(n,3)); d/=np.linalg.norm(d,axis=1)[:,None]
    for _ in range(14):                                             # packed by hand in a paper ball: nearly even, never quite
        v=d[:,None]-d[None]; r2=(v**2).sum(-1)+1e-3; f=(v/r2[...,None]**1.5).sum(1); d=d+f*.9/n**1.5*2.2; d/=np.linalg.norm(d,axis=1)[:,None]
    d+=g.normal(0,.10,(n,3)); w_=g.normal(size=(3,3)); d*=(1+.10*np.sin(d@w_.T*1.6).sum(1))[:,None]; d*=(1+g.normal(0,s['jit'],n).clip(-3*s['jit'],1.5*s['jit'])-(g.random(n)<.08)*g.uniform(.1,.45,n))[:,None]
    q=g.normal(size=3); q/=np.linalg.norm(q); d+=np.outer(d@q,q)*g.uniform(-.10,.02)       # the ball never breaks quite round
    l_=np.linalg.norm(d,axis=1)[:,None]; d*=np.minimum(l_,1.22+.05*g.random((n,1)))/l_
    o=dict(d=d.astype('f4'),br=np.exp(g.normal(0,.62,n)).astype('f4'),life=(s['life']*(1+g.normal(0,.09,n))).clip(.4).astype('f4'),ph=g.uniform(0,6.28,n).astype('f4'),dud=g.random(n)<.03); o['c']=np.cross(d,g.normal(size=(n,3))).astype('f4')*(s['R']*.030); o['f']=g.uniform(.65,1.5,n).astype('f4'); _m[s['i']]=o; return o
def reach(s,a): K=s['k']; return np.log1p(K*a)/np.log1p(K*s['life'])
def fall(s,a): tf=.9; return s['vt']*(a-tf*(1-np.exp(-a/tf)))
def heads(s,a):
    """where every star is at age a (n,) or scalar"""
    q=stars(s); a=np.broadcast_to(np.asarray(a,'f4'),(len(q['d']),)+np.shape(a)[1:]) if np.ndim(a)<2 else a; d=q['d'].reshape((len(q['d']),)+(1,)*(a.ndim-1)+(3,)); return s['C']+d*(s['R']*reach(s,a))[...,None]-UP*(fall(s,a)*q['f'].reshape((-1,)+(1,)*(a.ndim-1)))[...,None]+q['c'].reshape((len(q['d']),)+(1,)*(a.ndim-1)+(3,))*(1.25*a*a/(1+a*a))[...,None]+WIND*(.55*a)[...,None]
def burn(s,a,q):
    """light of a star at age a: catches at once, holds, gutters"""
    L=q['life'].reshape((-1,)+(1,)*(np.ndim(a)-1)); return ss(0,.03,a)*(1-ss(.72*L,L,a))
def comet(s,u):
    """the shell on its way up, u seconds after leaving the barge"""
    T=s['rise']; k=np.clip(u/T,0,1); g=np.random.default_rng(s['seed']+7); w=g.uniform(0,6.28,3); z=s['z']*(1-(1-k)**1.75); sw=1.5*np.sin(5.1*u+w[0])*k+.8*np.sin(11*u+w[1])*k; return BARGE-LF*(s['x']*(.30+.70*k)+(1-k)**1.5*g.choice([-1,1])*g.uniform(11,19)+sw)[...,None]+UP*(z+2.)[...,None]
def sparks(t,sh=.8/24):
    """every speck of light at film time t: positions (m,3), colour*energy (m,3), size in pixels at 1080p"""
    P,C,Z=fan(t)
    for s in S:
        a=t-s['t']
        u=a+s['rise']
        if 0<u<s['rise']+1.2:                                       # rising tail: gold dust that hangs and goes out
            g=np.random.default_rng(s['seed']+3); tab=g.random((2400,4)); j=np.arange(int(max(0,u-1.5)*640),int(min(u,s['rise'])*640)+1); e=j/640.; j=j%2400; p=comet(s,e); old=np.maximum(u-e,0); w=(np.exp(-old/.30)*.55+1.5*np.exp(-old/.055))*(.10+1.7*tab[j,3]**3)*(1-ss(s['rise']-.25,s['rise'],e)*.6)*(tab[(j*7)%2400,0]>.35*np.minimum(old/.5,1)); p=p+(tab[j,:3]-.5)*(.7+4.6*old**.7)[:,None]+WIND*old[:,None]*(.5+.8*tab[j,1:2])-UP*(old*old*4.5+old*2.)[:,None]; hot=np.exp(-old/.09)[:,None]; P.append(p); C.append((GOLD*(1-.55*hot)+WHITE*.55*hot)*(w*.34)[:,None]*(.6+.4*u/s['rise'])); Z.append(.50+.22*tab[j,0])
            if u<s['rise']: h=comet(s,u-np.linspace(0,sh,4)); P.append(h); C.append(np.tile(WHITE*3.2/4,(4,1))); Z.append(np.full(4,.95))
        if not 0<=a<s['life']*1.2+s['tau']*3.2: continue
        q=stars(s); n=len(q['d'])
        # trails: embers left hanging along the path, fixed where they were shed, so the grain of a trail does not crawl
        hz=s['R']/1.9; K=int(min(150,40+s['R']*.75)); x=np.linspace(0,1,K); amax=np.minimum(a,q['life'])[:,None]; lo=np.maximum(0,a-3.2*s['tau']); lo=np.minimum(lo,amax); mx=float(ss(.7,1.7,a)); e=lo+(amax-lo)*(x**1.6*(1-mx)+x*x*(3-2*x)*mx)[None] if lo.max()<1e-6 else lo+(amax-lo)*(1-(1-x)**1.8)[None]      # close together where it flies fast, and later where it falls fast too, or the falling end shows as a string of beads
        e=np.clip(e+np.random.default_rng(s['seed']+2).uniform(-.55,.55,e.shape)*np.gradient(e,axis=1)*ss(.9,2.2,a-e),lo,amax)      # an old trail is not a ruler
        old=np.maximum(a-e,0); lt=ss(1.2,3.,old); p=heads(s,e.astype('f4')); tab=np.random.default_rng(s['seed']+1).random((4096,4)).astype('f4'); j=((np.arange(n)[:,None]*131+np.floor(reach(s,e)*170).astype(int))%4096); r=tab[j]
        p=p+(r[...,:3]-.5)*(np.sqrt(old)*1.5*(1+1.2*lt))[...,None]+(WIND*.45)*old[...,None]-UP*(old*1.6*(1+.9*(r[...,3]-.5)*lt))[...,None]
        seg=np.gradient(reach(s,e),axis=1)*s['R']                    # metres of trail each speck stands for
        gn=ss(.03,.24,old); gl=(.35+1.1*r[...,3]**1.5)*gn+.80*(1-gn); tw=1.      # a fresh stroke is smooth, an old one is grain
        if s['kind'] in('willow','crown'): tw=.55+.9*(np.sin(t*39+r[...,3]*80)>.1)      # charcoal and titanium: it glitters as it hangs
        fr=np.exp(-old/s['stroke']); ig=float(np.exp(-a/.15)); w=(.42*np.exp(-old/s['tau'])+s['hot'][0]*(1+1.5*ig)*fr*ss(0,.06,a))*np.exp(-np.maximum(0,a-.92*q['life'])/(1.3 if s['kind']=='crown' else .34))[:,None]*burn(s,e,q)*gl*tw*seg*q['br'][:,None]*(.04+.96*ss(.06,.62,reach(s,e)))*(1-.90*ss(.22,1.1,a)*(1-ss(.12+.34*min(a,1.6)/1.6,.46+.34*min(a,1.6)/1.6,reach(s,e))))*ss(3.,45.,p[...,2])
        hot=np.exp(-old/(.55*s['stroke']))[...,None]; m_=np.minimum(1,s['hot'][1]+.75*ig)*hot; col=(s['trail']*(1-m_)+WHITE*m_)*(1+1.3*hot)
        if s['kind']=='pohutukawa': g_=ss(.80,.93,reach(s,e))[...,None]; col=col*(1-g_)+GOLD*1.5*g_       # gold tips on crimson threads
        if s['kind'] in('willow','crown'): c2=np.exp(-old/(s['tau']*.8))[...,None]; col=col*c2+C_(.9,.225,.036)*(1-c2)
        m=(w>.004)&~q['dud'][:,None]; P.append(p[m]); C.append((col*(s['a']*w*.55)[...,None])[m]); Z.append((.44+fr*(.10+.38*np.minimum(q['br'][:,None],1.9)))[m])
        # heads, smeared by a real shutter
        ns=9 if a>.4 else 30                                        # at first they cross 30 pixels while the shutter is open
        for k in range(ns):
            ak=a-sh*k/ns
            if ak<=0: continue
            b=burn(s,np.full(n,ak,'f4'),q)*q['br']*~q['dud']; tp=ss(.45,.62,ak/q['life'])[:,None]; c=s['head']*(1-tp)+s['tip']*tp; ig=float(np.exp(-ak/.17)); c=c*(1-.72*ig)+WHITE*.72*ig; b=b*(1+1.6*ig); pe=s['kind']=='peony'
            if pe: b=b*q['br']**.6                                  # no two stars alike
            if s['kind'] in('blue','peony'): b=b*(1-tp[:,0]*.75*(np.sin(ak*52+q['ph'])>-.1))        # last third: they wink
            m=b>.01; h_=heads(s,np.full(n,ak,'f4')); P.append(h_[m]); C.append((c*(b*s['b']*.27/ns*(1-.45*ss(0,1,ak/q['life']))*ss(3.,45.,h_[:,2]))[:,None])[m]); Z.append(((.30+.32*q['br'][m]).clip(.36,1.15) if pe else (.44+.20*q['br'][m]).clip(.42,.95))+.18*np.exp(-ak/.22))
        if s['seed']==32 and a>.95:                                  # this one crackles as it dies: each star goes off in a little cloud of white pops
            g=np.random.default_rng(4000+int(t*48)); on=g.random((n,7))<.30*ss(.95,1.15,a)*(1-ss(1.55,1.95,a)); i_,j_=np.nonzero(on); h=heads(s,np.full(n,min(a,1.5),'f4')); P.append(h[i_]+g.normal(0,5.5,(len(i_),3))); C.append(np.outer(np.minimum(g.exponential(1.25,len(i_))+.15,5.),SILV)); Z.append(.42+.40*g.random(len(i_))**2)
        if a<.55:                                                    # the break itself: white-hot for three or four frames, then it has flown apart
            f=np.exp(-a/.065)*(1.5 if s['i']==0 else 1.); wm=.90*float(np.exp(-a/.09)); k=np.random.default_rng(s['seed']+9).normal(size=(90,3))*(2.5+46*a); P.append(s['C']+k); C.append(np.tile(WHITE*wm+s['head']*(1-wm),(90,1))*f*17.); Z.append(np.full(90,3.4+9*a))
    if not P: return np.zeros((0,3)),np.zeros((0,3)),np.zeros(0)
    return np.concatenate(P).astype('f4'),np.concatenate(C).astype('f4'),np.concatenate(Z).astype('f4')
def lamp(s,t):
    """light the whole shell gives off at t: (r,g,b), 1 = the pōhutukawa shell at its brightest. Smooth on purpose: nothing strobes"""
    a=t-s['t']; q=(s['R']/158.)**1.3
    if a<-.02: return np.zeros(3)
    fl=np.exp(-max(a,0)/.18)*ss(-.01,.13,a); body=ss(0,.40,a)*np.exp(-max(a-.25,0)/(s['life']*.70))*(1-ss(s['life']*.8,s['life']+s.get('tl',s['tau'])*1.3,a)); c=s['head']*.8+s['trail']*.2
    if s['kind']=='pohutukawa': g_=ss(.7,1.3,a); c=c*(1-g_)+(.45*c+.55*GOLD)*g_
    mw=.26 if s['kind']=='pohutukawa' else .20; c=c*(1-mw)+mw*c.max()*WHITE; return q*dict(pohutukawa=1.9,blue=1.35).get(s['kind'],1.)*(fl*.38*(.55*WHITE+.45*c)+body*.80*c)
def tint(s,t):
    """colour of the burning stars themselves, for the water"""
    a=t-s['t']; k=ss(.45,.62,a/s['life']); c=(s['head']*(1-k)+s['tip']*k)*.45+s['trail']*.48+WHITE*.07; return c/c.max()
def puffs(t):
    """smoke: (centre, radius in m, how thick, light on it, 0 broad haze | 1 tight curl) of every puff"""
    P,R,A,K=[],[],[],[]
    for s in S:
        a=t-s['t']; q=stars(s); g=np.random.default_rng(s['seed']+5); n=len(q['d']); k=g.choice(n,64); r0=g.uniform(.10,.62,64); j=g.normal(0,3,(64,3)); v=g.uniform(.8,1.5,64); rr=g.uniform(5,13,64); aa=g.uniform(.3,1.,64); k2=g.choice(n,70); r2=g.uniform(.20,.85,70); v2=g.uniform(.7,1.5,70); s2=g.uniform(2.6,6.4,70); a2=g.uniform(.35,1.,70); j2=g.normal(0,2.,(70,3))
        if a>.08:
            c=s['C']+q['d'][k]*(s['R']*r0*reach(s,min(a,.8)))[:,None]+j+WIND*a*v[:,None]-UP*(1.2*a); P.append(c); R.append(rr*(s['R']/110)*(1+1.5*np.sqrt(a))); A.append(aa*ss(.05,.5,a)*np.exp(-a/7.)*.55); K.append(np.zeros(64))
            c=s['C']+q['d'][k2]*(s['R']*r2*reach(s,min(a,.6)))[:,None]+j2+WIND*a*v2[:,None]-UP*(1.6*a*v2)[:,None]; P.append(c); R.append(s2*(1+1.1*np.sqrt(a))); A.append(a2*ss(.2,1.0,a)*np.exp(-a/6.)*.95); K.append(np.ones(70))
        u=a+s['rise']
        if u>.2: e=np.linspace(0,min(u,s['rise']),26)[1:]; g=np.random.default_rng(s['seed']+6); old=u-e; P.append(comet(s,e)+WIND*old[:,None]*1.1+g.normal(0,1.,(25,3))*np.sqrt(old)[:,None]); R.append(2.+3.4*np.sqrt(old)); A.append(.30*ss(0,.4,old)*np.exp(-old/3.)); K.append(np.zeros(25))
    if not P: return None
    P,R,A,K=(np.concatenate(v) for v in (P,R,A,K)); L=np.zeros((len(P),3))
    for s in S:
        c=lamp(s,t)
        if c.max()>1e-4: d=np.linalg.norm(P-(s['C']-UP*fall(s,max(t-s['t'],0))*.6),axis=1); L+=c[None]*(1/(1+(d/(s['R']*.62))**2))[:,None]
    return P,R,A,L,K
