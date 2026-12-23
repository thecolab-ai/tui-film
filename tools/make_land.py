"""LINZ rasters -> build/geo/land_*.npz in local metres. x=E-1855340, y=N-5878600, z=m above sea level."""
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt as edt,gaussian_filter as gf,map_coordinates as mc,label
E0,N1=1852500,5882500; OX,OY=1855340,5878600
dem=np.load('assets/dem.npy');dsm=np.load('assets/dsm.npy');img=np.load('assets/img1.npy')
no=dem<-100; dem[no]=-1.2; dsm[no]=-1.2; dsm=np.maximum(dsm,dem)
# open sea = low ground connected to the east edge
lab,n=label(dem<.0); sea=lab==lab[4000,7990]
D=edt(sea)-edt(~sea); D=gf(D,3).astype('f4')                   # + offshore, - inland, metres
g=dem.copy(); g=np.where(D>0,np.minimum(g,.0)-.035*np.clip(D,0,None)*np.exp(-np.clip(D,0,None)/220)-.008*np.clip(D,0,400),g); w=np.clip((D+4)/8,0,1); z=np.where(abs(D)<8,gf(g,2.)*1.,g); 
near=dict(x0=-75,x1=112,y0=-330,y1=260); st=.4
xs=np.arange(near['x0'],near['x1']+.01,st); ys=np.arange(near['y0'],near['y1']+.01,st); X,Y=np.meshgrid(xs,ys)
def samp(a,x,y,o=1): return mc(a,[N1-(y+OY)-.5,(x+OX)-E0-.5],order=o,mode='nearest')
rng=np.random.default_rng(3)
Z=samp(gf(z,.7),X,Y,3); land=np.clip((Z-1.6)/2,0,1)
def nz(s,seed): r=np.random.default_rng(seed).normal(size=Z.shape); q=gf(r,s/st); return q/q.std()
Z=Z+land*(.10*nz(2.2,1)+.045*nz(.8,2)+.018*nz(.45,3))+.006*nz(3.,4)
np.savez_compressed('build/geo/land_near.npz',xs=xs.astype('f4'),ys=ys.astype('f4'),Z=Z.astype('f4'))
# fields for the sea, 1 m grid over the bay
bx=np.arange(-120,1500);by=np.arange(-2600,1300); BX,BY=np.meshgrid(bx,by); np.savez_compressed('build/geo/bay.npz',x0=-120,y0=-2600,D=samp(D,BX,BY).astype('f4'),Z=samp(z,BX,BY).astype('f4'))
# far terrain from the surface model (roofs, canopy), 3 m; textured by the aerial photo
s=3; H=dsm[::1,::1]; H=cv2.resize(H,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); H=.45*H+.55*gf(H,.8); Ds=cv2.resize(D,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); h,w=H.shape; H=np.where(Ds>0,np.minimum(H,.3)-np.clip(Ds,0,30)*.15,H)
G_=cv2.resize(gf(dem,2.5),None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); xx_=E0+(np.arange(w)+.5)*s-OX; yy_=N1-(np.arange(h)+.5)*s-OY; low=(G_<32)&(xx_[None]<900); H=np.where(low&(Ds<0),gf(G_,1.2),H)       # houses and Norfolk pines read as cones from the water
rocks=(cv2.resize(dem,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA)>.4); H=np.where(rocks,np.maximum(H,.3),H)
x=E0+(np.arange(w)+.5)*s-OX; y=N1-(np.arange(h)+.5)*s-OY; XX,YY=np.meshgrid(x,y); inn=(XX>near['x0']+3)&(XX<near['x1']-3)&(YY>near['y0']+3)&(YY<near['y1']-3)
i,j=np.meshgrid(np.arange(h-1),np.arange(w-1),indexing='ij'); f=np.stack([i*w+j,(i+1)*w+j,(i+1)*w+j+1,i*w+j+1],-1); ok=~(inn[:-1,:-1]&inn[1:,1:]); zz=np.stack([H[:-1,:-1],H[1:,:-1],H[1:,1:],H[:-1,1:]],-1); ok&=zz.max(-1)>-2.5; f=f[ok]
u,inv=np.unique(f,return_inverse=True); V=np.stack([XX.ravel()[u],YY.ravel()[u],H.ravel()[u]],1); np.savez('build/geo/land_far.npz',v=V.astype('f4'),f=inv.reshape(f.shape).astype('i4')); print('far',len(V),len(f),V.min(0),V.max(0))
im=img.transpose(1,2,0)[...,::-1]; cv2.imwrite('build/geo/ortho.jpg',im,[1,93])
im=np.load('assets/img_near.npy').transpose(1,2,0)[...,::-1]; cv2.imwrite('build/geo/ortho_near.jpg',im,[1,93])
