"""deflick5.py FRAMES ALT OUT: repairs the beach light in the frames of one bad render pass.
Blender 5.2.2 weighs lamps wrongly on objects with light linking, differently from run to run: in the first full render one pass in four gave the sand 13 to 40% too much or too little light. The other three passes agree with each other and with the list of shells (lib/fw.py) to 2%.
For every frame in ALT (a second render of the bad frames, closer to the truth) the light is brought to that of the frames before and after in FRAMES: ratio per colour, smoothed, on the beach and grass only (branches, birds, islands and sea were never wrong), so the frame keeps its own detail; the shining wet line at the water's edge takes its shape and light from the two frames beside it."""
import OpenEXR,numpy as np,cv2,sys,os,glob
from concurrent.futures import ProcessPoolExecutor as PX
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib')); import fw
A,B,O=sys.argv[1:4]; E=1.5e-3
def ps(f): return {k.replace('ViewLayer.',''):v for q in f.parts for k,v in q.channels.items()}
def light(n): return .09+sum(fw.lamp(s,(n+.5)/24.).max() for s in fw.S)*.95                     # how bright the beach should be, up to a constant (night sky .09)
def ratio(r,w,sx,sy):
    b=lambda x: cv2.GaussianBlur(x,(0,0),sx,sigmaY=sy)
    k=b(w); return b(r*w[...,None])/(k[...,None]+1e-4),k
def edge(z,sea,Y=np.arange(1080)[:,None]):
    """row where the water ends, per column"""
    w=(sea>=.5)&(z>5)&(Y>640)&(Y<840); ok=w.any(0); e=np.where(ok,1079-np.argmax(w[::-1],0),0); x=np.arange(1920); ok&=np.all([z[np.minimum(e+k,1079),x]>5 for k in (2,4,7)],0)      # a branch in front of the water's edge hides it: bridge the gap
    if ok.sum()<50: return np.full(1920,770.,'f4')
    e=np.interp(x,x[ok],cv2.medianBlur(e[ok].astype('f4').reshape(1,-1),5).ravel()); return cv2.GaussianBlur(e.astype('f4').reshape(1,-1),(0,0),2.5).ravel()
def strip(c,z,e,Y=np.arange(1080)[:,None]):
    """the shining wet line under that row: how its light differs from the plain sand just below it"""
    far=z>5; clear=cv2.erode(far.astype('u1'),np.ones((9,9),'u1'))>0; d=Y-e[None]; lo=((d>24)&(d<38)&clear).astype('f4'); hi=((d>-6)&(d<=24)&far).astype('f4'); b=lambda v: cv2.GaussianBlur(v.reshape(1,1920,-1).astype('f4'),(0,0),14,sigmaY=.1).reshape(1920,-1)      # the sand's level is read well clear of branches: a fairy light in front smears into the pixels round it
    base=b((c*lo[...,None]).sum(0))/(b(lo.sum(0))+1e-3); return hi,base,(c-base[None])*hi[...,None]
def gleam(c,z,e,PQ,g):
    """the line takes the mean shape it has in the two frames beside this one, moved to where the water ends here"""
    hi,base,ex=strip(c,z,e); X,Y=np.meshgrid(np.arange(1920,dtype='f4'),np.arange(1080,dtype='f4')); A,W=0,0
    for c2,z2,e2 in PQ:
        h2,_,x2=strip(c2,z2,e2); my=Y+(e2-e)[None]; A=A+cv2.remap(x2,X,my.astype('f4'),cv2.INTER_LINEAR); W=W+cv2.remap(h2,X,my.astype('f4'),cv2.INTER_LINEAR)
    new=A/(W[...,None]+1e-3)*g; have=(np.clip(W-.5,0,1)*hi)[...,None]; return np.maximum(c+(new-ex)*have,0),float(new[600:900].sum()/(ex[600:900].sum()+1e-6))
def fix(n):
    f=OpenEXR.File(f'{B}/f{n}.exr'); d=ps(f); p,q=(ps(OpenEXR.File(f'{A}/f{k}.exr')) for k in (n-1,n+1)); C=d['Combined'].pixels; c=np.log(np.maximum(C[...,:3].astype('f4'),0)+E); P,Q=(np.log(np.maximum(x['Combined'].pixels[...,:3].astype('f4'),0)+E) for x in (p,q))
    g=np.log(light(n)/np.sqrt(light(n-1)*light(n+1))); al=C[...,3].astype('f4'); z=d['Depth.Z'].pixels; sea=d['sea'].pixels[...,2].astype('f4')/np.maximum(al,1e-3); e=edge(z,sea); dn=np.arange(1080)[:,None]-e[None]
    r=np.clip((P+Q)/2+g-c,-.9,.9); mv=np.abs(P-Q).max(2); w0=np.exp(-(mv/.22)**2)*(al>.98)           # what moves between the neighbours has no say
    near=(z<5)&(w0>.5)&(c.max(2)>np.log(.004)); ref=np.median(r[near],0) if near.sum()>2000 else np.zeros(3)      # branches and birds were never wrong: whatever they say is how the light itself curves in that moment
    m=(z>=5)&(z<220)&(sea<.5)&(al>0); u=w0*m*(np.abs(dn-9)>17); R,k=ratio(r-ref,u,9,7); q4=lambda x: cv2.resize(x,(480,270),interpolation=cv2.INTER_AREA); R2,_=ratio(q4(r-ref),q4(u.astype('f4')),11,9); R2=cv2.resize(R2,(1920,1080),interpolation=cv2.INTER_LINEAR); t=np.clip(k/.12,0,1)[...,None]; T=np.where(m[...,None],R*t+R2*(1-t),0).astype('f4')
    info=[float(np.exp(ref.mean())),float(np.exp(np.median(T[m])))]
    new=np.maximum(np.exp(c+T)-E*np.exp(T),0)*(al>0)[...,None]; new,gm=gleam(new,z,e,[(x['Combined'].pixels[...,:3].astype('f4'),x['Depth.Z'].pixels,edge(x['Depth.Z'].pixels,x['sea'].pixels[...,2].astype('f4')/np.maximum(x['Combined'].pixels[...,3].astype('f4'),1e-3))) for x in (p,q)],float(np.exp(g-ref.mean()))); info.append(gm)
    N=[x['Combined'].pixels[...,:3].astype('f4') for x in (p,q)]; K=np.ones((5,5),'u1'); gg=np.exp(g-ref).astype('f4'); up=cv2.dilate(np.maximum(*N),K)*gg*1.02; dn_=cv2.erode(np.minimum(*N),K)*gg*.98; new=np.where(((z>=5)&(z<220)&(dn>-14)&(al>0))[...,None],np.clip(new,dn_,np.maximum(up,dn_)),new)      # and nothing on the beach may be brighter or darker than the frames on either side show there
    C[...,:3]=new.astype(C.dtype); f.write(f'{O}/.t{n}.exr'); os.replace(f'{O}/.t{n}.exr',f'{O}/f{n}.exr'); return n,[round(x,2) for x in info]
if __name__=='__main__':
    os.makedirs(O,exist_ok=True); N=sorted(int(os.path.basename(x)[1:5]) for x in glob.glob(B+'/f*.exr')); N=[n for n in N if n>1265]
    if len(sys.argv)>4: N=[int(k) for k in sys.argv[4].split(',')]
    with PX(12) as ex:
        for n,i in ex.map(fix,N): print(n,'light curve %.2f beach %.2f wet line %.2f'%tuple(i))
