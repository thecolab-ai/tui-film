"""Where the coastal bush stands on the headlands and Hauturu: greenness of the aerial photo on the LiDAR surface. -> build/geo/bush.npz (points) + bush0..3 meshes"""
import numpy as np,cv2,sys; sys.path.insert(0,'lib'); from geo_poh import M,unit,Noise
import numpy as np
E0,N1=1852500,5882500; OX,OY=1855340,5878600; g=np.random.default_rng(5)
d=np.load('build/geo/land_far.npz')['v']; im=cv2.imread('build/geo/ortho.jpg')[...,::-1].astype('f4')/255
x,y,z=d.T; r=np.hypot(x-20,y+20); k=(z>4)&(r<2600); d=d[k]; x,y,z=d.T; r=r[k]; c=cv2.GaussianBlur(im,(0,0),1.5)[np.clip((N1-(y+OY)).astype(int),0,7999),np.clip((x+OX-E0).astype(int),0,7999)]; lin=c**2.2; green=(lin[:,1]>lin[:,0]*1.0)&(lin.sum(1)<.55)
# bush, not lawns: rough or high ground, or an island
q=green&(r>330)&~((y<-300)&(x<900)&(z<26))&((z>14)|((x>900)&(z>5))|((y>250)&(x>60)&(z>6))); P=d[q]; r=r[q]; cell=np.where(r<1950,4.4,8.); key=np.stack([np.floor(P[:,0]/cell),np.floor(P[:,1]/cell),cell],1); _,i=np.unique(key,axis=0,return_index=True); P=P[i]; r=r[i]; P=P+np.stack([g.uniform(-1.2,1.2,len(P)),g.uniform(-1.2,1.2,len(P)),0*r-1.],1); s=np.where(r<1950,g.uniform(.75,1.45,len(P)),g.uniform(1.3,2.3,len(P))); np.savez('build/geo/bush.npz',p=P.astype('f4'),s=s.astype('f4')); print('bush',len(P),(r<1950).sum())
# keep only crowns that stand among others
from scipy.spatial import cKDTree
nb=np.array([len(a) for a in cKDTree(P[:,:2]).query_ball_point(P[:,:2],13.)]); ok=nb>=np.where(s>1.5,5,9); P,s,r=P[ok],s[ok],r[ok]
g3=np.random.default_rng(8); tl=[]                                 # the tree line behind the south end of the beach
for k in range(5200): x0=g3.uniform(-700,60); y0=-420-900*g3.random()**1.3; tl.append((x0,y0))
tl=np.array(tl); dm=np.load('build/geo/land_far.npz')['v']; kk=cKDTree(dm[:,:2]); dd,j=kk.query(tl); zz=dm[j,2]; m=(zz>3.2)&(dd<4); P=np.concatenate([P,np.stack([tl[m,0],tl[m,1],zz[m]-.5],1)]); s=np.concatenate([s,g3.uniform(1.,2.1,m.sum())]); np.savez('build/geo/bush.npz',p=P.astype('f4'),s=s.astype('f4')); print('bush kept',len(P))
for b in range(4):
    nz=Noise(b+3); m=M(); n=1900; u=unit(g.normal(size=(n,3))+[0,0,.35]); rad=2.6*(1+.42*nz(u*1.,1.7)+.30*nz(u*1.,4.)); p=u*rad[:,None]*[1.3,1.3,.70]+[0,0,.6]; nn=unit(u+g.normal(0,.55,(n,3))); t=unit(np.cross(nn,g.normal(size=(n,3)))); w=np.cross(nn,t); h=g.uniform(.16,.34,n)[:,None]; V=np.stack([p-t*h-w*h*.6,p+t*h*.3-w*h,p+t*h+w*h*.5,p-t*h*.4+w*h],1); m.add(V.reshape(-1,3),np.arange(n*4).reshape(-1,4),np.zeros((n*4,2)),0,np.repeat(g.random(n),4))
    a,bb=np.meshgrid(np.linspace(0,np.pi,9),np.linspace(0,2*np.pi,13)[:-1],indexing='ij'); q_=np.stack([np.sin(a)*np.cos(bb),np.sin(a)*np.sin(bb),np.cos(a)],-1).reshape(-1,3)*[2.0,2.0,1.6]+[0,0,.8]; i,j=np.meshgrid(np.arange(8),np.arange(12),indexing='ij'); m.add(q_,np.stack([i*12+j,i*12+(j+1)%12,(i+1)*12+(j+1)%12,(i+1)*12+j],-1).reshape(-1,4),np.zeros((len(q_),2)),0,0.); m.save(f'bush{b}')
