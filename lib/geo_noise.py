import numpy as np
def vn(x,y,s,seed):
    """smooth value noise, about unit range"""
    g=np.random.default_rng(seed).normal(size=(64,64)); u,v=np.asarray(x)/s+97.3,np.asarray(y)/s+31.7; i,j=np.floor(u).astype(int),np.floor(v).astype(int); a,b=u-i,v-j; a,b=a*a*(3-2*a),b*b*(3-2*b); q=lambda k,l:g[k%64,l%64]; return (q(i,j)*(1-a)+q(i+1,j)*a)*(1-b)+(q(i,j+1)*(1-a)+q(i+1,j+1)*a)*b
