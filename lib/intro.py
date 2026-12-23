"""The title shot (84 frames, 3.5 s) in front of the film. Lives on frames 737..820 of a private copy of the bake.
prep:   python lib/intro.py prep          (in the frozen folder: rewrites build/track.npz, birds.pkl, boughD)
finish: python lib/intro.py finish EXRDIR OUTDIR SCALE [frames]"""
import sys,os,numpy as np; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); R=HERE+'/..'
A,N=737,84
def prep():
    import pickle; T=dict(np.load(R+'/build/track.npz')); s=801; H=T['H'][s,1].copy(); e=T['eye'][s,1].copy(); T={k:v.copy() for k,v in T.items()}
    for i in range(N):
        for k,d in enumerate((-.25,0,.25)): u=(i+d)/N; T['H'][A+i,k]=H; T['eye'][A+i,k]=e+H[:,0]*(.055*u-.004)+H[:,1]*.002*np.sin(u*2.2)+H[:,2]*.0015*np.sin(u*3.1)
        T['foc'][A+i]=.78; T['ap'][A+i]=.0013; T['fov'][A+i]=T['fov'][s,1]; T['lid'][A+i]=0; T['ev'][A+i]=T['ev'][s,1]; T['air'][A+i]=0; T['flap'][A+i]=0
    for i,l in enumerate((.18,.55,.90,1.)): T['lid'][A+N-4+i]=l
    np.savez(R+'/build/track.npz',**T); B=pickle.load(open(R+'/build/birds.pkl','rb')); pickle.dump([b for b in B if b['shot']!='D'],open(R+'/build/birds.pkl','wb'))
    s_=open(HERE+'/geo_bough.py').read(); import film as F                    # more blossom, placed in the picture itself: (x, y, metres away, size, sprays)
    q0=np.load(R+'/../build/track.npz'); n=int(round(26.2*24-.5)); e0=q0['eye'][n,1]; hd=F.D(-24); fw,lf,up=np.array([np.cos(hd),np.sin(hd),0]),np.array([-np.sin(hd),np.cos(hd),0]),np.array([0,0,1.]); f=960/np.tan(np.radians(T['fov'][s,1]/2)); add=[]
    for x,y,d,r,k in ((1650,690,.86,.115,13),(1800,930,.74,.12,14),(620,975,.95,.095,12),(1880,520,.95,.10,10),(1400,1030,.92,.08,9)):
        p=e+d*(H[:,0]+H[:,1]*(960-x)/f+H[:,2]*(540-y)/f)-e0; add.append((round(float(p@fw),3),round(float(p@lf),3),round(float(p@up),3),r,k,.97,(-.15,0,.95)))
    s_=s_.replace("    S=[]\n","    C+="+repr(add)+"\n    S=[]\n").replace("OUT+'../track.npz'","OUT+'../../../build/track.npz'"); assert 'C+=' in s_; open(HERE+'/geo_bough_intro.py','w').write(s_); assert os.system(f'"{sys.executable}" "{HERE}/geo_bough_intro.py"')==0
    g=R+'/build/geo/boughD_shoots.npz'; q=dict(np.load(g)); tip=q['p']+q['n']*.15; d=np.minimum(np.linalg.norm(tip-e,axis=1),np.linalg.norm(q['p']-e,axis=1)); v=(tip-e)@H; k=(d>.56)|(v[:,0]<-.1); print('sprays kept',k.sum(),'of',len(k)); np.savez(g,**{a_:b_[k] for a_,b_ in q.items()})
def words(x,i,w,h):
    import cv2,script as S; from PIL import Image,ImageDraw
    k=w/1920.; out=float(1-S.ss(60,69,i)); im=Image.new('RGBA',(w,h),S.INK+(0,)); q=S.logo(w,int(600*k),1.); im.alpha_composite(q,(int(w/2-q.width/2),int(100*k))); d=ImageDraw.Draw(im); e=1.
    d.text((w/2,392*k),"New Zealand’s AI community",font=S.font('inter',int(58*k),600),fill=S.INK+(255,),anchor='mm'); d.text((w/2,(504+(1-e)*10)*k),"What grew from one",font=S.font('playfair',int(76*k),700),fill=S.INK+(int(255*e),),anchor='mm')
    d.text((w/2,600*k),"Auckland AI meetup?",font=S.font('playfair',int(76*k),700),fill=S.INK+(255,),anchor='mm')
    m=np.asarray(im,'f4')/255.; al=m[...,3:]*out; hz=np.clip(cv2.GaussianBlur(m[...,3],(0,0),w/45)*2.2,0,1)[...,None]*.42*out; x=x*(1-hz)+hz*np.array([.93,.86,.87],'f4'); return x*(1-al)+m[...,:3]*al
def one(a):
    import cv2,post; d,o,sc,i=a; cv2.setNumThreads(1); post.ED.LID={n_:0. for n_ in range(A,A+N)}; w,h=1920*sc//100,1080*sc//100; n=A+i; p=f'{d}/f{n:04d}.exr'
    if os.path.exists(p): c=post.load(p); c=cv2.resize(c,(w,h),interpolation=cv2.INTER_AREA) if c.shape[1]!=w else c
    elif i==N-1: return i,True
    else: return i,False
    if c is not None: z=1+.050*i/N; M=np.float32([[z,0,(1-z)*w/2],[0,z,(1-z)*h*.62]]); c=cv2.warpAffine(c,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); c=c*np.array([.72,.65,.80],'f4')      # before the sun has any heat
    y=(np.arange(h,dtype='f4')/h)[:,None,None]; post.SC.EV=post.SC.EV[:3]+[-1.15]+post.SC.EV[4:]; post.SC.type_on=lambda x,t,w_,h_,to: words(x*(1+(np.array([.95,.94,1.0],'f4')-1)*(1-post.ss(.15,.75,y))*(1-post.ss(.0,.35,x[...,:1]-x[...,2:3]))),i,w_,h_)      # Christmas-morning warmth in the upper sky
    cv2.imwrite(f'{o}/p{i:04d}.png',post.finish(c,n,w,h,True,30.)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2]); return i,True
if __name__=='__main__':
    if sys.argv[1]=='prep': prep()
    else:
        from multiprocessing import Pool; d,o,sc=sys.argv[2],sys.argv[3],int(sys.argv[4]); L=[int(k) for k in sys.argv[5].split(',')] if len(sys.argv)>5 else range(N); os.makedirs(o,exist_ok=True)
        with Pool(14) as P: r=P.map(one,[(d,o,sc,i) for i in L]); print('intro',len(r),'missing',[i for i,k in r if not k])
