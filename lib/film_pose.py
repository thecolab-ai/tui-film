import numpy as np
D=np.radians
def pose(ph,amp,glide_t,brake,fold=0.):
    """one moment of the stroke. ph 0 top of the downstroke. amp 0 = glide"""
    c,s=np.cos(ph),np.sin(ph); up=np.clip(-s,0,1)                               # s>0 going down
    fl=D(8)*(1-amp)+amp*(D(10)+D(48)*c); return dict(flap=fl,hand=(1-amp)*D(4)+amp*(D(16)*np.cos(ph-1.0)-D(6)),twist=amp*(D(30)*s)-D(5)*(1-amp)+D(2),sweep=amp*(D(24+14*brake)*np.clip(-np.cos(ph-.35),-.3,1)-D(2))+brake*D(6)*amp,fold=fold+amp*.42*up,bend=amp*.22*s+.06*(1-amp))
