"""Is the new performance identical to the rendered one for every kept frame? same.py OLDtrack OLDbirds"""
import numpy as np,pickle,sys
a=np.load(sys.argv[1]); b=np.load('build/track.npz'); N=1181
print('NF',len(a['shot']),len(b['shot'])); print({k:float(np.abs(a[k][:N].astype(float)-b[k][:N]).max()) for k in a})
A=pickle.load(open(sys.argv[2],'rb')); B=pickle.load(open('build/birds.pkl','rb')); print(len(A),len(B)); w=0
for p,q in zip(A,B):
    assert p['shot']==q['shot']; i=p['fr']<N; j=q['fr']<N; assert (p['fr'][i]==q['fr'][j]).all()
    for k,v in p.items():
        if isinstance(v,np.ndarray) and len(v)==len(i) and k!='fr' and v.ndim>1: w=max(w,float(np.abs(v[i]-q[k][j]).max()))
print('birds worst',w)
