"""look5.py FGDIR NAME n,n,n [scale] [text] : finish single night frames (sky from render/sky) -> tmp/NAME_n.png. KW='gain=2,...' goes to water.layer"""
import sys,os,time,numpy as np,cv2; sys.path.insert(0,'lib'); import nightpost as N
D,name=sys.argv[1:3]; L=[int(k) for k in sys.argv[3].split(',')]; sc=int(sys.argv[4]) if len(sys.argv)>4 else 100; w,h=1920*sc//100,1080*sc//100; tx=len(sys.argv)>5; N.WKW=eval('dict('+os.environ.get('KW','')+')') or N.WKW
def one(n):
    cv2.setNumThreads(2); c,z,e=N.load4(f'{D}/f{n:04d}.exr'); s=n
    while not os.path.exists(f'render/sky/f{s:04d}.exr'): s-=1; assert s>1180,'render the sky frames first'
    k=N.load4(f'render/sky/f{s:04d}.exr')[0][...,:3]; q=N.finish(N.rs(c,w,h),cv2.resize(z,(w,h),interpolation=cv2.INTER_NEAREST),N.rs(k,w,h),n,w,h,tx,N.rs(e,w,h))[...,::-1]; cv2.imwrite(f'tmp/{name}_{n}.png',q); return e is not None
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(min(12,len(L))) as P: print(P.map(one,L,chunksize=1))
