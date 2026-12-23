"""Where the yachts lie, for Blender and for the finishing."""
import math,numpy as np,fw
BOAT=[(-16.5,330.,(1.,.72,.42)),(10.8,360.,(1.,.74,.45)),(18.6,300.,(1.,.78,.52))]      # degrees right of the barge line, metres out
def boat_at(x,d,h=5.): a=fw.HD-math.radians(x); return np.array([fw.EYE[0]+math.cos(a)*d,fw.EYE[1]+math.sin(a)*d,h])
