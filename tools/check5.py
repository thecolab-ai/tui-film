"""check5.py DIR a:b : opens every night frame, removes broken ones, prints OK or BAD. (A file, not a heredoc: the process pool has to import it.)"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib')); import numpy as np
D=sys.argv[1]; A,B=(int(k) for k in sys.argv[2].split(':'))
def f(n):
    import nightpost as N; p=f'{D}/f{n:04d}.exr'
    try: q=N.load4(p); c,z=q[:2]; ok=c.shape==(1080,1920,4) and np.isfinite(c).all() and c[...,3].mean()>.3 and z is not None and c[...,:3].max()>.001
    except Exception as e: ok=False
    if not ok and os.path.exists(p): os.remove(p)
    return n,bool(ok)
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(8) as P: bad=[n for n,k in P.map(f,range(A,B)) if not k]
    print('BAD' if bad else 'OK',len(bad),bad[:20])
