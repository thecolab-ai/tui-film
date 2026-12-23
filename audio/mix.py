"""The whole soundtrack, from the same bake as the picture. python audio/mix.py -> audio/mix.wav, build/song_env.npy
Birds: Department of Conservation (NZ) recordings, CC BY 4.0. Instruments: VSCO 2 CE samples (CC0). Surf, air, wings, feet, leaves: synthesised."""
import numpy as np,os,sys,glob,re,subprocess,soundfile as sf
from scipy.signal import butter,sosfiltfilt,sosfilt,stft,istft,fftconvolve,resample_poly
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); sys.path.insert(0,R+'/lib'); SR=48000; import edit as ED; END=ED.END; N=int(END*SR); g=np.random.default_rng(3)
VS=os.environ.get('VSCO_DIR',R+'/assets/VSCO-2-CE')+'/'
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def filt(x,lo=None,hi=None,o=2):
    if lo and hi: s=butter(o,[lo,hi],'band',fs=SR,output='sos')
    elif lo: s=butter(o,lo,'high',fs=SR,output='sos')
    else: s=butter(o,hi,'low',fs=SR,output='sos')
    return sosfiltfilt(s,x,axis=0)
def load(f): r=subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout; return np.frombuffer(r,'f4').astype(float)
def clean(x,lo=750,amt=1.):
    """take the hiss of the field recording down so that several can be layered"""
    x=filt(x,lo=lo,o=4); f,t,Z=stft(x,SR,nperseg=1536,noverlap=1152); A=abs(Z); fl=np.quantile(A,.35,axis=1,keepdims=True)*1.9; G=np.clip((A-fl)/(A+1e-9),.04,1)**amt; k=np.ones(3)/3; G=np.apply_along_axis(lambda v:np.convolve(v,k,'same'),1,G); _,y=istft(Z*G,SR,nperseg=1536,noverlap=1152); return y[:len(x)]
D={k:load(R+f'/assets/doc/{f}.mp3') for k,f in (('a','tui-song-50'),('b','tui-song-42'),('c','46-tui-morning-chorus'),('m','morepork-song'))}; C={'a':clean(D['a']),'b':clean(D['b'],600),'c':clean(D['c'],600,.6),'m':clean(D['m'],500)}
def seg(k,a,b,fi=.02,fo=.15,src=C): x=src[k][int(a*SR):int(b*SR)].copy(); n=len(x); t=np.arange(n)/SR; return x*ss(0,fi,t)*ss(0,fo,n/SR-t)
def ir(T,seed,lo=300,hi=7000,pre=.012):
    q=np.random.default_rng(seed); n=int(T*1.6*SR); t=np.arange(n)/SR; x=q.normal(size=(n,2))*np.exp(-6.9*t/T)[:,None]*(t>pre)[:,None]; x=filt(x,lo,hi)
    for _ in range(9): k=int(q.uniform(.008,.09)*SR); x[k]+=q.normal(0,14,2)
    return x/np.sqrt((x**2).sum(0))
IRf=ir(1.5,1); IRh=ir(2.6,2,150,6000,.02)
mixd={}
def bus(n): return mixd.setdefault(n,np.zeros((N+SR*4,2)))
def put(b,x,t,gain=1.,pan=0.,wet=0.,far=0.,I=IRf,raw=False):
    """pan -1 left .. 1 right; wet: share of the space; far: air loss"""
    if far: x=filt(x,hi=11000*(1-far)+2200*far,o=1)
    if b=='foley' or (b=='song' and not raw): t=ED.ED(t)
    d=.0006*pan; L,Rr=np.cos((pan+1)*np.pi/4),np.sin((pan+1)*np.pi/4); y=np.stack([x*L,x*Rr],1); k=int(abs(d)*SR); y[:,0 if pan>0 else 1]=np.concatenate([np.zeros(k),y[:len(y)-k,0 if pan>0 else 1]]) if k else y[:,0 if pan>0 else 1]
    o=np.zeros((len(y)+len(I),2)); o[:len(y)]=y*(1-wet*.7)
    if wet: o+=np.stack([fftconvolve(y.mean(1),I[:,c]) for c in (0,1)],1)[:len(o)] if False else np.pad(np.stack([fftconvolve(y.mean(1),I[:,c]) for c in (0,1)],1),((0,1),(0,0)))*wet
    i=int(t*SR); B=bus(b); m=min(len(o),len(B)-i); B[i:i+m]+=o[:m]*gain
MP=[(0,0),(13.2,8.4),(20.8,16.),(31.,25.6),(39.6,34.2),(51.,45.2),(58.,53.2)]
mp=lambda t: float(np.interp(t,[a for a,_ in MP],[b for _,b in MP])); told=lambda t: np.interp(ED.SRC(t),[b for _,b in MP],[a for a,_ in MP])      # first edit's clock <-> this edit's
nrm=lambda x: x/(np.abs(x).max()+1e-9)
TR=dict(np.load(R+'/build/track.npz')); TR={k:v[ED.KEEP] for k,v in TR.items()}; tf=(np.arange(len(TR['shot']))+.5)/24; tt=np.arange(N)/SR; at=lambda v: np.interp(tt,tf,v); from scipy.ndimage import gaussian_filter1d as g1; soft=lambda v: at(g1(np.asarray(v,float),4,mode="nearest"))
# ------------------------------------------------------------------ voices
own=nrm(seg('a',133.95,137.7,fo=.6)); T0=.30; put('song',own,T0,.66,0,.22,raw=True)
env=np.zeros(int(END*240)+99); e=np.sqrt(filt(own**2,hi=14).clip(0)); e=e/e.max(); k=np.arange(int(len(own)/SR*240)); env[int(T0*240):int(T0*240)+len(k)]=np.clip(np.interp(k/240,np.arange(len(e))/SR,e)*2.2,0,1); np.save(R+'/build/song_env.npy',env)
rep=nrm(seg('a',34.25,37.6,fo=.5)); put('song',rep,3.55,.42,.55,.45,.25,raw=True)
V=[('b',5.4,8.5),('b',21.0,23.4),('b',35.2,38.9),('b',43.3,48.2),('b',50.2,53.9),('b',84.9,87.0),('b',92.2,96.6),('b',109.6,112.5),('b',113.9,116.3),('a',5.9,10.2),('a',38.3,42.4),('a',56.0,60.0),('a',106.0,112.2),('b',97.0,101.6),('b',134.2,138.8)]
PL=[(14.0,9,.24,-.5,.4),(15.7,0,.22,.55,.35),(17.2,2,.26,-.35,.4),(18.4,11,.20,.8,.5),(19.8,5,.28,-.7,.35),(20.8,8,.22,.4,.5),(22.3,3,.20,.75,.5),(24.6,10,.17,.8,.6),(26.2,6,.24,.6,.45),(28.0,12,.17,.35,.5),(29.4,7,.26,.3,.35),(31.3,13,.15,-.7,.6),(33.6,4,.12,.7,.6),(37.4,9,.13,-.6,.6),(39.2,2,.20,-.4,.45),
 (40.9,0,.26,.3,.35),(41.8,14,.24,-.6,.4),(42.9,6,.24,.7,.4),(43.6,3,.24,-.2,.45),(44.6,11,.20,.5,.5),(45.2,13,.24,-.8,.45),(46.1,12,.18,.2,.5),(46.9,4,.24,.85,.45),(47.6,2,.22,-.45,.5),(48.6,7,.22,.4,.5),(49.2,10,.18,-.75,.55),(50.1,8,.18,.65,.55),(51.0,0,.13,-.3,.65),(52.2,9,.10,.5,.7)]
for t,i,gn,p,w in PL: k,a,b=V[i]; put('song',nrm(seg(k,a,b)),mp(t),gn,p,w,.25+.5*w-.15)
put('song',nrm(seg('b',21.0,23.35)),30.05,.50,.45,.16)                     # the friend, a metre away
put('song',nrm(seg('a',96.9,103.,fo=1.)),39.4,.50,0,.42)                    # our own phrase again, now with everyone
put('song',nrm(seg('a',133.95,138.6,fo=1.)),47.2,.34,0,.5,.2)
ch=nrm(C['c'][int(11*SR):int(58*SR)]); ch2=nrm(C['c'][int(60*SR):int(107*SR)]); n=N+4*SR
bed=np.zeros((n,2)); off=int(9*SR); L=min(len(ch),n-off); bed[off:off+L,0]+=ch[:L]; bed[off:off+L,1]+=ch2[:L]; bed=.8*bed+.35*bed[:,::-1]; tn=told(np.arange(n)/SR); bed*=(.05*ss(14,19,tn)+.05*ss(20,30,tn)-.03*ss(31,32,tn)+.16*ss(40,47,tn)-.11*ss(50.5,54.5,tn)-.08*ss(55,58,tn))[:,None].clip(0)*(1-ss(49.0,50.9,ED.SRC(np.arange(n)/SR)))[:,None]; bus('song'); mixd['song']+=bed
# the night: a ruru, and one far off that answers; one last tūī
S_T=lambda t: ED.ED(t)
put('night',nrm(seg('m',20.38,21.5,fi=.04,fo=.2)),S_T(51.30),.20,-.45,.45,.15); put('night',nrm(seg('m',28.2,29.4,fi=.04,fo=.2)),S_T(52.45),.08,.7,.7,.4)
put('night',nrm(seg('a',133.95,135.35,fo=.4)),S_T(70.75),.17,.25,.5,.2)
# fireworks: the same list as the picture. Light first; the sound comes after it at 343 m/s, then once more off the headland
import fw
HEAD=fw.EYE+np.array([330.,420.,10.])                        # the cliff on the left
NEAR=.43                                                     # heard as if 280 m off (0.8 s), so that a bang never lands on the next shell
def boom(R_,seed,air):
    q=np.random.default_rng(seed); n=int(3.2*SR); t=np.arange(n)/SR; w=q.normal(size=n); k=(R_/158.)**.6
    crack=filt(w,220,3600)*np.exp(-t/.030)*(1-np.exp(-t/.0012))*1.1; body=filt(q.normal(size=n),45,260)*np.exp(-t/.17)*(1-np.exp(-t/.004))*3.2; f=62*np.exp(-t/.35)/k+30; sub=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/.26)*(1-np.exp(-t/.006))*1.25
    roll=filt(q.normal(size=n),40,190)*np.exp(-t/.85)*(1-np.exp(-t/.12))*(.6+.4*np.interp(t,np.arange(0,3.3,.11),q.random(30)))*1.0; return (filt(crack,hi=air)+body+sub+roll)*k
for s_ in fw.S:
    C_s=s_['C']; d=NEAR*np.linalg.norm(C_s-fw.EYE)/343.; pan=float(np.clip(s_['x']/260.,-.7,.7)); b=boom(s_['R'],s_['seed'],3000); b=b/4.2; T_=S_T(s_['t'])
    put('boom',b,T_+d,1.,pan,.10,0,I=IRh); e=d+.55*(np.linalg.norm(C_s-HEAD)+np.linalg.norm(HEAD-fw.EYE)-np.linalg.norm(C_s-fw.EYE))/343.; put('boom',filt(b,hi=520),T_+e,.38,-.75,.25,0,I=IRh); put('boom',filt(b,hi=260),T_+e+.62,.16,.6,.4,0,I=IRh)
    q=np.random.default_rng(s_['seed']+1); n=int(.35*SR); t_=np.arange(n)/SR; th=filt(q.normal(size=n),50,420)*np.exp(-t_/.045)*(1-np.exp(-t_/.003)); put('boom',nrm(th)*.23,T_-s_['rise']+NEAR*np.linalg.norm(fw.BARGE-fw.EYE)/343.,1.,pan*.3,.25)
    if s_['kind'] in('willow','crown','peony'):              # charcoal and titanium spit as they fall
        dur=s_['life']*.9; n=int(dur*SR); x=np.zeros(n+4000); m=int(150*dur*(s_['R']/120.))
        for _ in range(m): u=q.beta(1.6,1.8)*n; l=int(q.uniform(50,240)); u=int(u); x[u:u+l]+=q.normal(size=l)*np.exp(-np.arange(l)/l*5)*q.uniform(.1,1.)**2
        x*=1-.55*ss(1.0*SR,1.9*SR,np.arange(len(x))) if s_['kind']=='crown' else 1.       # the last one hushes as the logo comes up
        put('boom',nrm(filt(x,900,6500))*(.125 if s_['kind']!='crown' else .115),T_+d+.45,1.,pan,.3,.2)
    if s_['seed']==32:                                       # and this is the one that is seen to crackle, .95 to 1.95 s after it breaks: a rush of small dry pops
        n=int(1.25*SR); x=np.zeros(n+4000)
        for u in q.beta(1.7,1.5,330)*n: l=int(q.uniform(40,170)); u=int(u); x[u:u+l]+=q.normal(size=l)*np.exp(-np.arange(l)/l*6)*q.uniform(.15,1.)**2
        put('boom',nrm(filt(x,1300,7500))*.16,T_+d+.90,1.,pan,.25,.2)
def lift(seed,n): q=np.random.default_rng(seed); e=np.arange(n)/SR; return nrm(filt(q.normal(size=n),50,420)*np.exp(-e/.07)*(1-np.exp(-e/.003)))
for t0_ in sorted({q_['t0'] for q_ in fw.FAN}): put('boom',lift(int(t0_*100),int(.5*SR))*.20,S_T(t0_)+NEAR*np.linalg.norm(fw.BARGE-fw.EYE)/343.,1.,0,.25)      # the low comets leave the barge together: one soft thump a wave
# ------------------------------------------------------------------ surf, read from the same sea clock as the picture
import sea as SEA
def pink(n,q): w=np.fft.rfft(q.normal(size=n)); f=np.fft.rfftfreq(n,1/SR); return nrm(np.fft.irfft(w/np.sqrt(np.maximum(f,20)),n))
P=[pink(N,np.random.default_rng(50+k)) for k in range(6)]; low=[filt(p,60,420) for p in P]; mid=[filt(p,400,2600) for p in P]; hi=[filt(p,2500,11000) for p in P]
EY=TR['eye'][:,1]; clock=np.array([100.,67.8,67.8,200.,260.,300.])[TR['shot']]+ED.KEEP/24; D0=np.load(R+'/build/geo/bay.npz'); dist=-SEA.bil(D0['D'],float(D0['x0']),float(D0['y0']),EY[:,0],EY[:,1]); dd=np.sqrt(np.clip(dist+6,2,None)**2+EY[:,2]**2)
for j in range(6):
    y=EY[:,1]+(-60,-35,-12,14,40,75)[j]; wob=.55*np.sin(y*.021+1.)+.35*np.sin(y*.047+.2)+.2*np.sin(y*.11+2.); q=(clock+2.4+wob*.9)/8.5; m=np.floor(q); age=(q-m)*8.5; A=.62+.38*np.sin(m*.9+1)*np.sin(m*.37); r=np.hypot(dd,(-60,-35,-12,14,40,75)[j]); lev=A*(7./(r+5))
    boom=lev*np.exp(-np.clip(age,0,99)/1.5)*(1-np.exp(-age/.10)); wash=lev*np.exp(-((age-2.3)/1.7)**2)+.22*lev; fizz=lev*np.exp(-((age-3.9)/1.6)**2)*np.clip(12/(r+4),0,1); pan=(-.6,-.35,-.1,.15,.4,.65)[j]*(1 if j%2 else -1)
    x=low[j]*soft(boom)*1.5+mid[j]*soft(wash)*.9+hi[j]*soft(fizz)*1.1; bus('surf')[:N]+=np.stack([x*np.cos((pan+1)*np.pi/4),x*np.sin((pan+1)*np.pi/4)],1)*2.0
# ------------------------------------------------------------------ air, wings, leaves, feet
sp=np.linalg.norm(np.gradient(EY,axis=0),axis=1)*24; sp[np.r_[True,np.diff(TR['shot'])!=0]|np.r_[np.diff(TR['shot'])!=0,True]]=7.; air=TR['air'][:,1]; s2=at(np.clip(sp/9,0,1.4)**1.8*air); wl,wr=pink(N,np.random.default_rng(71)),pink(N,np.random.default_rng(72)); bus('air')[:N]+=np.stack([filt(w,90,700)*1.3+filt(w,700,3200)*.45 for w in (wl,wr)],1)*(s2*(.6+.4*np.sin(tt*2.1)*np.sin(tt*.9+1)))[:,None]*.55
ph=np.unwrap(TR['ph'][:,1]); amp=TR['flap'][:,1]*air; pp=at(ph); aa=at(amp); st=np.clip(np.sin(pp),0,1)**2.2; up=np.clip(-np.sin(pp),0,1)**3*.35; w1=g.normal(size=N); whirr=filt(w1,700,2600)*.42+filt(w1,140,700)*1.3; st=np.clip(np.sin(pp)*.5+.5,0,1)**3; f=whirr*(st+up*.6)*at(g1(amp,3)); bus('wing')[:N]+=np.stack([f*(1+.25*np.sin(pp*.5)),f*(1-.25*np.sin(pp*.5))],1)*.085
import pickle
for b in pickle.load(open(R+'/build/birds.pkl','rb')):           # others passing: their wings, by distance and side
    if b['kind']!='fly': continue
    ok_=np.isin(b['fr'],ED.KEEP); fr=np.searchsorted(ED.KEEP,b['fr'][ok_]); b={k:(v[ok_] if isinstance(v,np.ndarray) and len(v)==len(ok_) else v) for k,v in b.items()}; d=b['bo'][:,1]-EY[fr]; r=np.linalg.norm(d,axis=1); H=TR['H'][fr,1]; side=-(d*H[:,:,1]).sum(1)/r; t_=tf[fr]; a=np.interp(tt,t_,b['amp'][:,1]*np.clip(1.1/r,0,1.)**1.3,left=0,right=0); p_=np.interp(tt,t_,np.unwrap(b['ph'][:,1])); q=filt(np.random.default_rng(b['seed']).normal(size=N),900,3600)*(np.sin(p_)*.5+.5)**3*a; pn=np.interp(tt,t_,side)*.8; bus('wing')[:N]+=np.stack([q*np.cos((pn+1)*np.pi/4),q*np.sin((pn+1)*np.pi/4)],1)*.075
def rustle(t,dur,gn,pan,seed,hz=60):
    q=np.random.default_rng(seed); n=int(dur*SR); x=np.zeros(n)
    for _ in range(int(hz*dur)): k=int(q.uniform(0,n-900)*1.); m=int(q.uniform(120,900)); x[k:k+m]+=q.normal(size=m)*np.exp(-np.arange(m)/m*5)*q.uniform(.2,1)
    x=filt(x,1500,9000)*np.sin(np.pi*np.arange(n)/n)**.7; put('foley',nrm(x),t,gn,pan,.08)
def tick(t,gn,pan,seed): q=np.random.default_rng(seed); n=int(.05*SR); x=q.normal(size=n)*np.exp(-np.arange(n)/SR*180); x=filt(x,500,3800)+.6*np.sin(2*np.pi*q.uniform(240,360)*np.arange(n)/SR)*np.exp(-np.arange(n)/SR*70); put('foley',nrm(x),t,gn,pan,.1)
for i,(t,a) in enumerate(((7.90,.10),(7.93,.08),(25.68,.12),(25.75,.09),(33.46,.10),(45.3,.10),(45.36,.08))): tick(t,a,(-.2,.2)[i%2],i)
for i,(t,d,a,p) in enumerate(((5.75,.7,.04,.4),(7.7,.8,.20,0),(9.6,.6,.12,.5),(10.7,.6,.12,.4),(12.3,.6,.12,.5),(24.7,1.0,.20,.3),(25.5,.7,.16,0),(27.1,1.2,.09,.1),(28.9,.4,.06,.1),(33.2,.8,.2,0),(34.4,1.3,.18,0),(45.2,.8,.14,0))): rustle(t,d,a,p,200+i)
# ------------------------------------------------------------------ music, in the key of the bird: its bell note is D flat, 35 cents low
TUNE=-.35; BASE={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}; SM={}
def lib(name,path,pat,octave=1):
    L=[]
    for f in sorted(glob.glob(VS+path+'/*.wav')):
        m=re.search(pat,os.path.basename(f)); 
        if m: L.append((12*(int(m[3])+octave)+BASE[m[1]]+(1 if m[2] else 0),f))
    SM[name]=L
P_=r'_([A-G])(#?)(\d)_'; lib('vc','Strings/Cello Section/susvib',P_+'v1',2); lib('vc2','Strings/Cello Section/susvib',P_+'v3',2); lib('va','Strings/Viola Section/susvib',P_+'v1',2); lib('va2','Strings/Viola Section/susvib',P_+'v2',2); lib('vn','Strings/Violin Section/susVib',P_+'v1',2); lib('vn2','Strings/Violin Section/susVib',P_+'v2',2); lib('hp','Strings/Harp',P_,1); lib('pn','Keys/Upright Nr1',P_+'pp_RR1',1); lib('pm','Keys/Upright Nr1',P_+'mf_RR1',1); lib('hn','Brass/F Horn/sus',P_+'v2',2)
_w={}; 
def f0(x):                                             # measured pitch of a sample: names in libraries differ by octaves
    s=x[int(.25*SR):int(.25*SR)+32768]; s=s if len(s)==32768 else np.pad(s,(0,32768-len(s))); X=np.abs(np.fft.rfft(s*np.hanning(32768),1<<17)); f=np.fft.rfftfreq(1<<17,1/SR); h=np.array([sum(np.interp(q*k,f,X)/k**.5 for k in range(1,7)) for q in F0]); return 69+12*np.log2(F0[h.argmax()]/440)
F0=440*2**((np.arange(24,100,.05)-69)/12)
def note(ins,midi,t,dur,vel,pan=0.,wet=.3,att=.01,rel=.25,b='music'):
    m0,fn=min(SM[ins],key=lambda q:abs(q[0]-midi))
    if fn not in _w:
        x,sr=sf.read(fn); x=x.mean(1) if x.ndim>1 else x; x=resample_poly(x,SR,sr) if sr!=SR else x; k=np.argmax(np.abs(x)>.02*np.abs(x).max()); x=x[max(0,k-100):]; _w[fn]=x/np.sqrt((x[:SR]**2).mean()+1e-9)*.1
    x=_w[fn]; r=2**((midi+TUNE-m0)/12); n=int(min(len(x)/r-2,(dur+rel*3)*SR)); y=np.interp(np.arange(n)*r,np.arange(len(x)),x); q=np.arange(n)/SR; y=y*np.clip(q/att,0,1)*np.where(q<dur,1,np.exp(-(q-dur)/rel))*np.clip((n-np.arange(n))/2000,0,1); put(b,y,t,vel,pan,wet,I=IRh)
if __name__=='__main__':
    for k,L in SM.items():                             # check octave naming against measured pitch
        d=[]
        for m,f in L[2:8]: x,sr=sf.read(f); x=x.mean(1) if x.ndim>1 else x; x=resample_poly(x,SR,sr) if sr!=SR else x; d.append(f0(x)-m)
        o=12*round(np.median(d)/12); SM[k]=[(m+o,f) for m,f in L]; print(k,len(L),'octave shift',o,'residual',np.round(np.median(d)-o,2))
    Db,Eb,F_,Gb,Ab,Bb,C_=49,51,53,54,56,58,60; CH=dict(Db=(37,[49,56,61,65]),Bbm=(34,[53,58,61,65]),Gb=(30,[54,58,61,66]),Ab=(32,[51,56,60,63]),DbF=(41,[53,56,61,68]),AbC=(36,[51,56,63,68]),Gb9=(30,[56,58,61,65]))
    PR=['Db','Bbm','Gb','Ab','DbF','Gb','Bbm','Ab','Gb9','Db','Bbm','Ab','Gb','AbC','Ab','Db','Bbm','Gb','Ab']; bt=.55; t0=ED.ED(8.4); S_=ED.SRC
    note('vc',49,2.6,3.4,.35,-.2,.5,1.2,.8); note('va',56,3.9,2.0,.28,.2,.5,1.,.8)
    lv=lambda t: np.interp(told(t),[13,21,30.5,31.5,39,41.8,46.2,50.5,53,56],[.42,.62,.66,.36,.42,.80,1.05,.95,.55,.4])
    for i,c in enumerate(PR):
        b,ns=CH[c]; t=t0+i*4*bt; 
        if t>ED.ED(49.0): break
        k=lv(t); big=S_(t)>34.4; note('vc2' if big else 'vc',b+12,t,2.25,.62*k,-.25,.35,.22,.35); note('va2' if big else 'va',ns[1],t,2.25,.42*k,.25,.4,.25,.35); note('va',ns[2],t,2.25,.36*k,.1,.4,.25,.35); note('vn',ns[3]+(12 if big else 0),t,2.25,.34*k,-.1,.45,.3,.4); note('pm' if big else 'pn',b+12,t,2.,.42*k,0,.3,.004,.5)
        if big: note('vn2',ns[2]+12,t,2.25,.34*k,.3,.45,.25,.4); note('vc2',b,t,2.25,.5*k,-.1,.3,.25,.35)
        ar=[0,2,3,1,2,3,1,2] if i%2 else [0,1,2,3,2,1,3,2]
        for j,q in enumerate(ar):
            if 25.6<S_(t+j*bt/2)<33.6 and j%2: continue
            m=ns[q]+12*(1+(j in(3,6) and big)); note('hp',m,t+j*bt/2+g.normal(0,.006),.9,(.46+.12*(j%4==0))*k*g.uniform(.85,1.1),.35*np.sin(j),.35,.002,.4)
            if big or S_(t)<25.6 and j%2==0: note('pn',m,t+j*bt/2+g.normal(0,.006),.6,.20*k,-.2,.35,.002,.3)
    for t,m,d,v in ((34.8,65,1.6,.5),(36.45,68,.5,.45),(37.0,68,1.1,.5),(38.1,66,1.,.5),(39.2,73,2.1,.66),(41.4,70,1.,.55),(42.5,68,1.,.52),(43.6,66,1.9,.48),(45.8,65,2.6,.40)): t=ED.ED(t); note('va2',m,t,d,v*.8,.05,.45,.05,.4); note('vn2',m+12,t,d,v*.55,-.2,.45,.08,.4)
    e_=ED.ED                                              # the new ending. Dusk: the harmony thins out and sinks. Then the theme again, one step per burst, home to D flat on the biggest
    for t,ns,b,k in ((49.05,[53,58,61,65],46,.42),(50.35,[54,58,61,66],42,.26)): [note('va',m_,e_(t),1.5,.40*k*1.4,.2*(j-1),.5,.45,.7) for j,m_ in enumerate(ns[:3])]; note('vc',b,e_(t),1.6,.55*k,-.2,.45,.4,.8); [note('hp',m_+12,e_(t)+.10+j*.24,2.,.34*k*1.3,.3-.2*j,.5,.002,.8) for j,m_ in enumerate(ns[::-1])]
    note('vc',49,e_(51.5),2.2,.20,-.1,.6,.9,.8); note('vn2',80,e_(51.7),1.6,.11,.2,.6,.8,.5)
    TH=[(52.75,'Db',1.25,.80),(54.0,'DbF',1.1,.78),(55.15,'Gb',1.15,.84),(56.3,'Ab',1.05,.80),(57.40,'Bbm',1.05,.86),(58.45,'Gb',1.0,.86),(59.50,'Gb9',1.0,.92),(60.65,'Ab',1.5,1.0),(62.38,'Db',2.6,1.20),(65.0,'Gb',1.6,.70),(66.6,'Bbm',1.6,.60),(68.2,'Gb',1.6,.57),(69.8,'Ab',1.5,.54),(71.3,'Db',2.3,.60)]
    for t,c,d,k in TH:
        b,ns=CH[c]; T_=e_(t); note('vc2',b+12,T_,d,.60*k,-.25,.35,.10,.45); note('vc2',b,T_,d,.45*k,-.1,.35,.12,.45); note('va2',ns[1],T_,d,.42*k,.25,.4,.12,.4); note('va2',ns[2],T_,d,.36*k,.1,.4,.12,.4); note('vn2',ns[3]+12,T_,d,.34*k,-.1,.45,.14,.45); note('vn2',ns[2]+12,T_,d,.30*k,.3,.45,.14,.45); note('pm',b+12,T_,d,.52*k,0,.3,.004,.6); note('pm',b,T_,d,.36*k,0,.3,.004,.6)
        st=.275 if t<64.9 else .55
        for j in range(int(d/st+.01)): m_=ns[[0,2,3,1,2,3,1,2][j%8]]+12*(1+(j%8 in(3,6))); note('hp',m_,T_+j*st+g.normal(0,.006),.9,(.44+.12*(j%4==0))*k*g.uniform(.85,1.1),.35*np.sin(j),.35,.002,.4); note('pn',m_,T_+j*st+g.normal(0,.006),.6,.20*k,-.2,.35,.002,.3)
    for t in (52.75,59.50,62.38): [note('hp',m_,e_(t)-.42+j*.06,1.6,.24+.03*j,-.3+.1*j,.4,.002,.6) for j,m_ in enumerate((61,65,68,73,77,80,85))]
    for t,m_,d,v in ((52.75,65,1.2,.52),(54.0,68,1.05,.50),(55.15,70,1.1,.54),(56.3,68,1.0,.52),(57.40,73,1.0,.56),(58.45,70,1.0,.54),(59.50,73,.95,.58),(60.65,75,1.4,.60),(62.38,77,2.4,.72),(65.0,73,1.5,.42),(66.6,70,1.5,.38),(68.2,70,1.5,.38),(69.8,68,1.4,.36),(71.3,65,2.2,.38)): note('va2',m_,e_(t),d,v*.8,.05,.45,.05,.4); note('vn2',m_+12,e_(t),d,v*.6,-.2,.45,.08,.45)
    [note('pn',m_,e_(71.75)+j*.10,1.8,.30,.2*(j-2)/3,.4,.003,.9) for j,m_ in enumerate((61,65,68,73,77))]
    # balance
    put('pre',nrm(seg('a',34.25,37.6,fo=.8)),.35,.95,.35,.5,.2); [note('hp',m_,.05+j*.07,3.,.42,.25*(j-2)/3,.4,.003,1.,b='pre') for j,m_ in enumerate((49,56,61,65,68))]; note('vc',49,.0,3.4,.40,-.2,.45,.5,.5,b='pre'); note('va',56,.2,3.2,.30,.2,.45,.6,.5,b='pre'); note('hp',73,1.0,2.4,.34,.2,.45,.003,.8,b='pre')
    G_=dict(night=1.1,boom=1.15,song=1.15,surf=.95,air=.42,wing=2.6,foley=1.3,music=.36); out=np.zeros((N,2)); lids=1
    for k,v in mixd.items():
        if k=='pre': continue
        v=v[:N]; print(k,'rms dB',round(20*np.log10(np.sqrt((v**2).mean())+1e-9)+20*np.log10(G_[k]),1)); 
    sng=np.sqrt(filt((mixd['song'][:N]**2).mean(1),hi=3).clip(0)); duck=1/(1+2.2*np.clip(sng/.12,0,1.5)*.75); mixd['music'][:N]*=duck[:,None]; sr_=ED.SRC(tt); dip=(ss(38.5,39.5,sr_)*(1-ss(44.6,45.4,sr_)))[:,None]; mixd['music'][:N]-=filt(mixd['music'][:N],2000,6000)*dip*.45; mixd['music'][:N]*=1-.22*dip; mixd['surf'][:N]*=(1+.9*ss(25.8,26.6,sr_)*(1-ss(29.3,30.,sr_)))[:,None]; mixd['surf'][:N]=filt(mixd['surf'][:N],hi=9000,o=1); mixd['surf'][:N]*=(1-.35*ss(49.2,51.0,sr_)+.75*ss(51.0,53.2,sr_))[:,None]      # at night the sea is the room we are in
    bm=np.sqrt(filt((mixd['boom'][:N]**2).mean(1),hi=2.2).clip(0)); mixd['music'][:N]*=((1-.13*ss(52.2,53.0,sr_)*(1-ss(63.6,65.,sr_)))/(1+.42*np.clip(bm/.07,0,1.2)))[:,None]      # the music steps back for each bang
    if os.environ.get('STEMS'):
        for k in ('music','boom','surf','song','night','air'):
            if k in mixd: print('%-6s'%k,' '.join('%4.0f'%(20*np.log10(np.sqrt(((mixd[k][int(a*SR):int((a+1)*SR)]*G_[k])**2).mean())+1e-9)) for a in range(int(S_T(49.)),int(END))),flush=True)
    out=sum(mixd[k][:N]*G_[k] for k in mixd if k!='pre'); out=filt(out,lo=32); out*=(ss(0,.6,tt)*ss(0,.9,END-tt))[:,None]
    # the title, 3.5 s in front: the same dawn, a distant tūī, the first chord
    PRE=69/24; m=int((PRE+.6)*SR); pre=np.zeros((m,2)); a=int(ED.ED(46.)*SR); pre+=mixd['surf'][a:a+m]*G_['surf']*.9; q=mixd['pre'][:m]; pre+=q*G_['music']; tp=np.arange(m)/SR; pre*=(ss(0,.25,tp)*ss(0,.6,tp[-1]-tp))[:,None]; k=int(PRE*SR); full=np.zeros((k+len(out),2)); full[:m]+=pre; full[k:]+=out; out=full
    import pyloudnorm as pl; M=pl.Meter(SR); 
    for _ in range(3):
        out*=10**((-14.2-M.integrated_loudness(out))/20); pk=np.abs(out).max(1); th=.80; w=int(.004*SR); from_=np.lib.stride_tricks.sliding_window_view(np.pad(pk,(w,w)),2*w+1).max(1); gr=np.minimum(1,th/np.maximum(from_,1e-9)); gr=np.convolve(np.pad(gr,(w,w),'edge'),np.hanning(2*w+1)/np.hanning(2*w+1).sum(),'valid'); out*=np.minimum(gr,1)[:,None]
    print('LUFS',round(M.integrated_loudness(out),2),'peak dB',round(20*np.log10(np.abs(out).max()),2)); sf.write(R+'/audio/mix.wav',out,SR,subtype='PCM_24')
