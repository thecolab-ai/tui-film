"""every frame there, right size, not black, no holes"""
import sys,os,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
import post; from multiprocessing import Pool
d=sys.argv[1]; H=int(sys.argv[2]) if len(sys.argv)>2 else 1080
def f(n):
    if post.TR['lid'][n,1]>=.995: return None
    p=f'{d}/f{n:04d}.exr'
    if not os.path.exists(p): return n,'missing'
    try: c=post.load(p)
    except Exception as e: os.remove(p); return n,'unreadable'
    if c is None or c.shape[0]!=H: os.remove(p); return n,'size'
    m=c.mean(-1); z=(m<=0).mean()
    if m.mean()<1e-5 or z>.2: os.remove(p); return n,f'black {z:.2f}'
if __name__=='__main__':
    with Pool(12) as P: b=[x for x in P.map(f,range(post.NF)) if x]
    print('OK all frames' if not b else f'BAD {len(b)}: {b[:20]}')
