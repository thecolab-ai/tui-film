import cv2,numpy as np,sys
o,c=sys.argv[1],int(sys.argv[2]); I=[cv2.imread(f) for f in sys.argv[3:]]; h,w=I[0].shape[:2]; I=[cv2.resize(i,(w,h)) for i in I]
while len(I)%c: I.append(I[0]*0)
cv2.imwrite(o,np.vstack([np.hstack(I[k:k+c]) for k in range(0,len(I),c)]))
