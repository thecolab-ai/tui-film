"""mixcheck.py NEW OLD: level of the first part against the old mix, loudness and gaps second by second"""
import sys,numpy as np,soundfile as sf
a,r=sf.read(sys.argv[1]); b,_=sf.read(sys.argv[2]); db=lambda x: 20*np.log10(np.sqrt((x**2).mean())+1e-9)
print('len',len(a)/r); print('first 46 s, new minus old dB',' '.join('%.1f'%(db(a[i*r:(i+4)*r])-db(b[i*r:(i+4)*r])) for i in range(0,44,4)))
print('from 44 s, half seconds:',' '.join('%d'%db(a[int(i*r):int((i+.5)*r)]) for i in np.arange(44,len(a)/r-.4,.5))); print('peak',np.abs(a).max(),'quietest 0.25 s',min(db(a[int(i*r):int((i+.25)*r)]) for i in np.arange(.2,len(a)/r-.8,.25)))
