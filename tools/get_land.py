# LINZ (CC BY 4.0) Whangamata: DEM, DSM 1 m, aerial 2025. Saves assets/land_*.npy in NZTM.
import rasterio,numpy as np,sys
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from pyproj import Transformer
T=Transformer.from_crs(4326,2193,always_xy=True)
print('beach',T.transform(175.873,-37.205))
E0,E1,N0,N1=1852500,1860500,5874500,5882500
EL='/vsicurl/https://nz-elevation.s3.ap-southeast-2.amazonaws.com/waikato/waikato_2021/%s_1m/2193/%s.tiff'
IM='/vsicurl/https://nz-imagery.s3.ap-southeast-2.amazonaws.com/waikato/thames-coromandel_2025_0.1m/rgb/2193/%s.tiff'
def mosaic(urls,res,bands,fill):
    W,H=int((E1-E0)/res),int((N1-N0)/res); out=np.full((bands,H,W),fill,np.float32 if bands==1 else np.uint8)
    for u in urls:
        try: d=rasterio.open(u)
        except Exception as e: print('ERR',u,e); continue
        b=d.bounds; e0,e1,n0,n1=max(E0,b.left),min(E1,b.right),max(N0,b.bottom),min(N1,b.top)
        if e0>=e1 or n0>=n1: continue
        w,h=round((e1-e0)/res),round((n1-n0)/res); a=d.read(list(range(1,bands+1)),window=from_bounds(e0,n0,e1,n1,d.transform),out_shape=(bands,h,w),resampling=Resampling.average)
        x,y=round((e0-E0)/res),round((N1-n1)/res); nd=d.nodata
        s=out[:,y:y+h,x:x+w]; a=a[:,:s.shape[1],:s.shape[2]]; s=s[:,:a.shape[1],:a.shape[2]]
        ok=(a!=nd)&(a>-100) if bands==1 else np.broadcast_to(a.max(0)>0,a.shape)
        s[ok]=a[ok]; print(u[-24:],b,flush=True)
    return out
Q=['BB36_10000_%s'%q for q in ('0401','0402','0501','0502')]
np.save('assets/dem.npy',mosaic([EL%('dem',q) for q in Q],1,1,-999)[0]); np.save('assets/dsm.npy',mosaic([EL%('dsm',q) for q in Q],1,1,-999)[0])
Q=['BB36_5000_%s'%q for q in ('0801','0802','0901','0902','1001','1002')]
np.save('assets/img.npy',mosaic([IM%q for q in Q],.5,3,0))
