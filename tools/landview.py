import numpy as np,cv2
d=np.load('assets/dem.npy');s=np.load('assets/dsm.npy');i=np.load('assets/img.npy')
print(d.shape,(d<-100).mean(),(s<-100).mean(),d[d>-100].min(),d.max(),(i.max(0)==0).mean())
im=cv2.resize(i.transpose(1,2,0),(1400,1400),interpolation=cv2.INTER_AREA)[...,::-1]
q=np.where(d<-100,0,d);gy,gx=np.gradient(q);sh=np.clip(.5+(gx-gy)*.5,0,1);v=cv2.resize((sh*200).astype(np.uint8),(1400,1400),interpolation=cv2.INTER_AREA)
im=im.copy()
for k in range(1,16): cv2.putText(im,str(1852500+k*500)[-4:],(int(k*87.5),12),0,.4,(255,255,255));cv2.putText(im,str(5882500-k*500)[-4:],(0,int(k*87.5)),0,.4,(255,255,255))
cv2.imwrite('tmp/land_img.jpg',im);cv2.imwrite('tmp/land_dem.jpg',v)
