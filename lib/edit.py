"""The cut: which rendered frames play, in order. Source time = the clock lib/film.py was baked on; film time = what the viewer sees.
Every jump sits inside a whip of the head, where the picture is all blur."""
import numpy as np
NIGHT0,NF=1181,1769                                                       # source frames from NIGHT0 on are finished by lib/nightpost.py, the ones before by lib/post.py
KEEP=np.array([n for n in range(NF) if not (74<=n<140 or 786<=n<796 or 802<=n<819)]); FPS=24
_s=(KEEP+.5)/FPS; _o=(np.arange(len(KEEP))+.5)/FPS; END=len(KEEP)/FPS
LID={798:.18,799:.55,800:.86,801:.97}                                        # the eyes close on the flowers, before the bare sea
def ED(t): return float(np.interp(t,_s,_o,left=t))                       # source seconds -> film seconds
def SRC(t): return np.interp(t,_o,_s)                                     # film seconds -> source seconds
