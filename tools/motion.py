"""camera and bird motion from the bake: turn per frame, its change, bird jumps on screen, closest passes"""
import numpy as np,pickle
T=np.load('build/track.npz'); H,E,sh,lid=T['H'][:,1],T['eye'][:,1],T['shot'],T['lid'][:,1]; n=len(sh); D=np.degrees
tr=np.array([D(np.arccos(np.clip((np.trace(H[i].T@H[i+1])-1)/2,-1,1))) for i in range(n-1)]); cut=(np.diff(sh)!=0)&~((sh[:-1]==1)&(sh[1:]==2)); tr[cut]=0; ac=np.abs(np.diff(tr)); ac[cut[:-1]|cut[1:]]=0
for k,nm in enumerate('ABCDEF'): m=sh[:-1]==k; i=np.where(m)[0]; j=i[tr[i].argmax()]; print(nm,'max turn %.1f deg/frame at %.2f s, mean %.2f'%(tr[j],j/24,tr[i].mean()))
j=np.where(cut==0)[0]; b=np.where((sh[:-1]==1)&(sh[1:]==2))[0][0]; print('B/C seam: move %.3f vs %.3f m, turn %.2f vs %.2f'%(np.linalg.norm(E[b+1]-E[b]),np.linalg.norm(E[b]-E[b-1]),tr[b],tr[b-1]))
for q in pickle.load(open('build/birds.pkl','rb')):
    if q['kind']=='perch': continue
    fr=q['fr']; P=np.einsum('nji,nj->ni',H[fr],q['bo'][:,1]-E[fr]); r=np.linalg.norm(P,axis=1); v=np.linalg.norm(np.diff(q['bo'][:,1],axis=0),axis=1)*24; vis=(P[:,0]>0)&(abs(P[:,1]/P[:,0])<.9)&(abs(P[:,2]/P[:,0])<.5)
    a=np.linalg.norm(np.diff(q['bo'][:,1],2,axis=0),axis=1)*576
    if (q['kind']=='fly') or (r[vis].min() if vis.any() else 9)<1.2 or a.max()>120: print(q['shot'],q['seed'],q['kind'],'near %.2f m'%(r[vis].min() if vis.any() else 9),'speed %.1f..%.1f'%(v.min(),v.max()),'accel max %.0f'%a.max(),'in view %d/%d'%(vis.sum(),len(fr)))
