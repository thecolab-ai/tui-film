"""sweep.py VIDEO : single frames that differ from both neighbours, by area of the picture (value 0-255, @x,y). This is what shows a beach that flickers; stills and contact sheets do not. Healthy: beach under 8, water and sides under 20"""
import subprocess,numpy as np,sys
W,H=192,108; ss=(1181-23.5)/24
v=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',f'{ss:.4f}','-i',sys.argv[1],'-vf',f'scale={W}:{H}:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,'u1').reshape(-1,H,W,3).astype('f4')
d=np.abs(v[1:-1]-(v[:-2]+v[2:])/2).max(3); mv=np.abs(v[2:]-v[:-2]).max(3); e=np.maximum(d-mv*.5,0); n0=1182; Y,X=np.mgrid[0:H,0:W]*10
def zone(nm,m):
    q=e*m[None]; p=np.sort(q.reshape(len(q),-1),1)[:,-12:].mean(1); i=np.argsort(-p)[:8]; out=[]
    for k in i: y,x=np.unravel_index(q[k].argmax(),q[k].shape); out.append(f'{n0+k}:{p[k]:.0f}@{x*10},{y*10}')
    print(nm,'median %.1f'%np.median(p),' '.join(out))
zone('beach middle',((Y>750)&(Y<830)&(X>600)&(X<1300)).astype(float)); zone('water',((Y>600)&(Y<750)).astype(float)); zone('left',((Y>600)&(X<600)).astype(float)); zone('right',((Y>420)&(X>1320)).astype(float))
