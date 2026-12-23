"""soften.py PNGDIR OUTDIR: eases the moments that fail tools/flash.py (red blossom, grass and wet sand rushing past; nothing strobes). Works on finished pictures, writes only the frames it changes. No frame is dimmed.
LIGHT: in the fast foreground below a slanted line, coarse light and dark patches are drawn towards their surroundings (space only).
RED: in the pohutukawa the purest reds lose a little purity (WCAG counts R/(R+G+B) of 0.8 and up, linear). Holding every red under 0.8 passes easily but turns the trees pink: don't.
CALM: the blossom close-up only shimmers, so there a soft gain map evens each patch out over a few frames. The pictures themselves are never blended.
Frames are output frames (24 fps, p0000 = 0 s). Windows fade in and out, or begin and end in a blink (203-204, 616-618) or whip-pan (651-654, 697-700), where the change cannot be seen."""
import sys,os,cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
# first, full from, full to, last, purity taken off
RED=[(203,204,276,296,.105),(565,590,617,618,.03)]
# first, last (whole shot between two whip-pans), sigma in frames, sigma in space (share of the width)
CALM=[(655,696,2,.0025)]
# first, full from, full to, last, strength, mask starts at this height on the left and right edge, fade height (all as shares of the picture)
LIGHT=[(296,308,330,338,.35,.62,.62,.16),(330,340,364,376,.40,.80,.62,.16),(452,464,494,506,.50,.60,.60,.16)]
Y=np.array([.0722,.7152,.2126],'f4')
def bloom(v): return np.clip((.36-v[...,1]/(v[...,2]+1e-5))/.14,0,1)  # 1 on red petals, 0 on gold grass, sand and leaves
def ease(i,a,b,c,d):
    t=min(1,max(0,(i-a)/(b-a)),max(0,(d-i)/(d-c))) if a<=i<=d else 0
    return t*t*(3-2*t)
def lin(v): return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype('f4')
def enc(v): v=np.clip(v,0,1); return np.where(v<=.0031308,v*12.92,1.055*v**(1/2.4)-.055)
def soften(im,i,get):
    v=lin(im.astype('f4')/255); H,W=v.shape[:2]; hit=False
    for a,b,c,d,e in RED:
        t=ease(i,a,b,c,d)
        if t<=0: continue
        # a little green and blue is added until red's share of the light is u; most of the brightness that adds is taken off again
        hit=True; s=v.sum(-1); q=v[...,2]/(s+1e-5); u=q-e*t*np.clip((q-.6)/.2,0,1)*bloom(v); L=v@Y+1e-5; v=v+np.maximum(0,v[...,2]/(u+1e-5)-s)[...,None]*np.array([.52,.48,0],'f4'); v=v*((L/(v@Y+1e-5))**.6)[...,None]
    for a,b,st,r in CALM:
        if not a<=i<=b: continue
        hit=True; N=range(max(a,i-3*st),min(b,i+3*st)+1); M=[cv2.GaussianBlur(cv2.resize(v if j==i else lin(get(j).astype('f4')/255),(W//4,H//4),interpolation=cv2.INTER_AREA),(0,0),r*W/4) for j in N]
        w=np.exp(-.5*((np.array(N)-i)/st)**2); B=sum(x*y for x,y in zip(M,w/w.sum())); v=v*cv2.resize(np.clip((B+.004)/(M[i-N[0]]+.004),.5,2).astype('f4'),(W,H),interpolation=cv2.INTER_LINEAR)
    for a,b,c,d,k,yl,yr,f in LIGHT:
        t=ease(i,a,b,c,d)
        if t<=0: continue
        hit=True; L=cv2.resize(v@Y,(W//8,H//8),interpolation=cv2.INTER_AREA)+.004; g=np.log(L); h,w=L.shape
        d1=cv2.GaussianBlur(g,(0,0),w*.006); d2=cv2.GaussianBlur(g,(0,0),w*.07)
        yy,xx=np.mgrid[0:h,0:w]; m=np.clip((yy/h-(yl+(yr-yl)*xx/w))/f,0,1); m=m*m*(3-2*m)
        G=np.exp(np.clip(k*t*m*(d2-d1),-.7,.7)).astype('f4'); v=v*cv2.resize(G,(W,H),interpolation=cv2.INTER_CUBIC)[...,None]
    if not hit: return None
    n=np.random.default_rng(i).random((H,W,1),'f4')-.5  # dither, so skies do not band
    return np.clip(enc(v)*255+.5+n*.5,0,255).astype('u1')
def job(x):
    p,o,i=x; get=lambda j: cv2.imread(f'{p}/p{j:04d}.png'); r=soften(get(i),i,get); cv2.imwrite(f'{o}/p{i:04d}.png',r,[cv2.IMWRITE_PNG_COMPRESSION,2]); return i
if __name__=='__main__':
    p,o=sys.argv[1:3]; os.makedirs(o,exist_ok=True); cv2.setNumThreads(1)
    F=sorted({i for w in RED+LIGHT for i in range(w[0],w[3]+1) if ease(i,*w[:4])>0}|{i for w in CALM for i in range(w[0],w[1]+1)})
    with ProcessPoolExecutor(12) as ex: print(len(list(ex.map(job,[(p,o,i) for i in F]))),'frames changed')
