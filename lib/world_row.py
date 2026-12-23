"""Where the pōhutukawa stand: (kind, x, y, turn, scale, detailed). Read by the picture and by the flight path."""
import numpy as np,os
GEO=os.path.join(os.path.dirname(os.path.abspath(__file__)),"../build/geo/")
ROW=[('tA',-1.,0.,0.3,1.0,1),('tC',-3.,13.5,2.1,1.05,1),('tB',2.,24.,4.0,1.1,1),('tA',-6.,36.,3.4,.95,0),('tC',1.,49.,.6,1.0,0),('tB',-4.,60.,1.,1.1,0),('tC',-1.,-14.,5.0,1.0,1),('tA',-5.,-29.,1.9,1.08,0),('tB',2.,-42.,.2,1.15,0),('tA',-3.,-56.,4.4,.92,0),('tC',2.,-71.,2.8,1.,0),('tA',-6.,-88.,.9,1.05,0),('tB',-20.,7.,2.5,1.1,0),('tC',-24.,-16.,3.6,1.1,0),('tA',-30.,24.,5.2,1.,0),('tA',-34.,-38.,2.2,1.,0),('tB',-2.,-105.,1.2,1.2,0),('tC',-5.,-124.,4.,1.05,0),('tA',-3.,76.,2.7,1.,0),('tC',-8.,95.,5.9,1.1,0)]
def place(e,ground):
    t,x,y,r,s,_=e; R=np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]]); return R,np.array([x,y,float(ground(x,y))-.12]),s
def nodes(e,ground):
    d=np.load(GEO+e[0]+'_shoots.npz'); R,o,s=place(e,ground); return d['P']*s@R.T+o,d['R']*s
def shoots(e,ground):
    d=np.load(GEO+e[0]+'_shoots.npz'); R,o,s=place(e,ground); return d['p']*s@R.T+o,d['n']@R.T
