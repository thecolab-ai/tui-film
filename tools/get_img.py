import re,numpy as np
s=open('tools/get_land.py').read().split("Q=['BB36_10000")[0]; exec(s)
def IMU(d): return '/vsicurl/https://nz-imagery.s3.ap-southeast-2.amazonaws.com/waikato/%s/rgb/2193/%%s.tiff'%d
A=['BB36_5000_%s'%q for q in ('0801','0802','0803','0901','0902','0903','1001','1002','1003')]
np.save('assets/img1.npy',mosaic([IMU('waikato_2021-2023_0.3m')%q for q in A],1,3,0))
E0,E1,N0,N1=1855040,1855640,5878250,5878950
np.save('assets/img_near.npy',mosaic([IMU('thames-coromandel_2025_0.1m')%'BB36_5000_0902'],.2,3,0))
