"""passes5.py DIR [from to]: raw night frames whose light disagrees with both neighbours, block by block (48 x 27). The render goes in four interleaved passes, so a fault in one pass shows as every fourth frame. A shell's first frame is listed too; that is real."""
import OpenEXR,numpy as np,cv2,sys
from concurrent.futures import ProcessPoolExecutor as PX
D=sys.argv[1]; A,B=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (1262,1769)
def f(n):
    c=[q.channels['ViewLayer.Combined'].pixels for q in OpenEXR.File(f'{D}/f{n}.exr').parts if 'ViewLayer.Combined' in q.channels][0].astype('f4')
    return cv2.resize(np.clip(np.nan_to_num(c),0,4)[...,:3].sum(2),(48,27),interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    with PX(16) as ex: L=np.log(np.array(list(ex.map(f,range(A,B),chunksize=8)))+2e-3)
    r=L[1:-1]-(L[:-2]+L[2:])/2; m=np.abs(r)>.05+.5*np.abs(L[2:]-L[:-2]); k=m.sum((1,2)); bad=[(A+1+i,int(k[i]),float(np.median(r[i][m[i]]))) for i in np.where(k>=40)[0]]
    print(len(bad),'frames off in 40 or more of 1296 blocks:',' '.join(f'{n}:{c}/{v:+.2f}' for n,c,v in bad))
