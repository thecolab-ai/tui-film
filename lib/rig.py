"""Animated things inside Blender: camera, own wings, beak, feet, other birds. Mesh motion uses two shape keys that a driver turns on at the shutter's ends."""
from bl import *; import bird as B
from mats_bird import bird_mats
TR=dict(np.load(ROOT+'/build/track.npz')); SH=.25
def lin(): bpy.context.preferences.edit.keyframe_new_interpolation_type='LINEAR'
def moving(name,v,f,uv,m,mats,attrs,c):
    o=mesh(name,v,f,uv,m,mats,attrs,c=c); o.shape_key_add(name='b'); 
    for n,e in (('p','max(0,(floor(frame+.5)-frame)*4)'),('q','max(0,(frame-floor(frame+.5))*4)')):
        k=o.shape_key_add(name=n); d=k.driver_add('value').driver; d.type='SCRIPTED'; d.expression=e
    return o
def setv(o,V):
    """V: (3, n, 3) at shutter open, middle, close"""
    K=o.data.shape_keys.key_blocks
    for k,i in ((K[0],1),(K[1],0),(K[2],2)): k.data.foreach_set('co',np.asarray(V[i],'f4').ravel())
    o.data.vertices.foreach_set('co',np.asarray(V[1],'f4').ravel()); o.data.update()
def m4(R,p): m=np.eye(4); m[:3,:3]=R; m[:3,3]=p; return Matrix(m.tolist())
CAMR=np.array([[0,0,-1.],[-1,0,0],[0,1,0]])                  # camera axes (x right, y up, -z view) in the head frame (fwd, left, up)
def key(o,M,fr,prev=None):
    l,q,s=M.decompose(); 
    if prev and q.dot(prev)<0: q.negate()
    o.location=l; o.rotation_mode='QUATERNION'; o.rotation_quaternion=q; o.keyframe_insert('location',frame=fr); o.keyframe_insert('rotation_quaternion',frame=fr); return q.copy()
def cam_rig(sc,frames):
    lin(); cam=camera(sc,80); d=cam.data; d.dof.use_dof=True; q=None; d.dof.aperture_blades=0
    for n in frames:
        for k,dt in enumerate((-SH,0,SH)): q=key(cam,m4(TR['H'][n,k]@CAMR,TR['eye'][n,k]),n+dt,q)
        d.lens=18/math.tan(math.radians(TR['fov'][n,1]/2)); d.keyframe_insert('lens',frame=n); d.dof.focus_distance=TR['foc'][n,1]; d.dof.keyframe_insert('focus_distance',frame=n); d.dof.aperture_fstop=d.lens/1000./TR['ap'][n,1]; d.dof.keyframe_insert('aperture_fstop',frame=n)
    return cam
def feather_attrs(c,i): return {'col':c,'iri':i}
def body_mesh(name,M,R,c,cut=None,head=None,slim=1.):
    v,f,uv,co,ir,m=M.out(); v=v*np.array([1.+(1-slim)*.55,slim,slim])+np.array([0,0,.008*(1-slim)])
    if cut is not None: keep=(v[f][:,:,0].max(1)<cut); f,m=f[keep],m[keep]
    if head: v=B.turn_head(v,*head)
    return mesh(name,v,f,uv,m,R,feather_attrs(co,ir),c=c)
class Own:
    """what a tūī sees of itself, plus the hidden body that casts the shadow"""
    def __init__(s,R,c,frames,shot):
        s.w=[]; s.c=c
        if TR['air'][frames].max()>0:
            for side in (1,-1):
                q=np.load(ROOT+'/build/pc2/own%d.npz'%side); s.fr={int(n):i for i,n in enumerate(q['fr'])}; s.V=getattr(s,'V',{}); s.V[side]=q['V'][[s.fr[n] for n in frames if n in s.fr]] if True else None; s.ix={n:i for i,n in enumerate([n for n in frames if n in s.fr])}; o=moving('own%d'%side,s.V[side][0,1],q['f'],q['uv'],None,R[:1],feather_attrs(q['col'],q['iri']),c); s.w.append((side,o))
        lin(); M=B.body(seed=5,tailspread=.5); th=np.linspace(0,2*np.pi,33)[:-1]; q=B.surf(np.full(32,.0485),th); M.add(np.concatenate([q,[[.054,0,.012]]]),np.array([[i,(i+1)%32,32,32] for i in range(32)]),None,B.BLUE,.3,0); s.body=body_mesh('ownbody',M,R,c,cut=.0545); s.shade=body_mesh('ownshade',B.body(seed=6,hi=False),R,c); s.shade.visible_camera=False; s.body.visible_shadow=False
        s.body.hide_render=True
        s.beak=[]
        for up in (0,1):
            M=B.Mesh(); B.beak(M); v,f,uv,co,ir,m=M.out(); h=len(v)//2; sl=slice(h*(1-up),h*(2-up)); ok=(f.min(1)>=h*(1-up))&(f.max(1)<h*(2-up)); s.beak.append(mesh('beak%d'%up,(v[sl]-np.array([.1005,0,.029]))*np.array([1.08,.44,.52]),f[ok]-h*(1-up),uv[sl],m[ok],R,feather_attrs(co[sl],ir[sl]),c=c))
        if True: [setattr(b,'hide_render',True) for b in s.beak]
        qs=[None]*3
        for n in frames:
            for k,dt in enumerate((-SH,0,SH)):
                H,e=TR['H'][n,k],TR['eye'][n,k]; g=TR['gape'][n,k]; hinge=e+H@np.array([.0250,0,-.0215+TR['blift'][n,k]])
                for j,o in enumerate(s.beak): a=g*(.22 if j else -.72)-.08; c_,s_=np.cos(a),np.sin(a); qs[j]=key(o,m4(H@np.array([[c_,0,-s_],[0,1,0],[s_,0,c_]]),hinge),n+dt,qs[j])
                qs[2]=key(s.body,m4(TR['bR'][n,k],TR['bo'][n,k]),n+dt,qs[2]); key(s.shade,m4(TR['bR'][n,k],TR['bo'][n,k]),n+dt)
    def frame(s,n):
        for side,o in s.w:
            on=n in s.ix; o.hide_render=not on
            if on: setv(o,s.V[side][s.ix[n]])
def feet_mesh(R,c,P,along,fwd,seed=0,own=False):
    """two feet round the perch at P. along: branch direction, fwd: bird's forward (horizontal)."""
    al=unit3(along); f=unit3(fwd-al*(fwd@al)); u=np.cross(f,al); u=u*np.sign(u[2]); obs=[]
    for sd,tw in ((1,.10),(-1,-.16)):
        M=B.Mesh()
        for p,r,m in B.foot(): B.scutes(M,p,r,m) if m==2 else M.add(*B.tube(p,r,10),None,(.012,.012,.013),0,1)
        k=np.linspace(0,2.4 if own else 1,24 if own else 9)[:,None]; leg=np.array([0,0,.0005])+k*np.array([-.020,sd*-.004,.036]); B.scutes(M,leg,np.interp(k[:,0],[0,.15,1],[.0033,.0025,.0024]),2)
        g=np.random.default_rng(seed+sd+1)                                       # feathered thigh
        for _ in range(0 if own else 420): t=g.uniform(.62,1.35); a=g.uniform(0,6.28); q=np.array([0,0,.0005])+t*np.array([-.020,sd*-.004,.036]); n_=np.array([np.cos(a),np.sin(a),.2]); d=unit3(np.array([.25,0,-1.])+n_*.35); v,ff,uv=B.feather(g.uniform(.009,.015),.0052,.5,0,.2,.08,nu=6,nv=4,tip=.45); y=unit3(np.cross(n_,d)); z=np.cross(d,y); M.add(v[:,:1]*d+v[:,1:2]*y+v[:,2:]*z+q+n_*np.interp(t,[.62,1.35],[.002,.010]),ff,uv,np.array(B.BLUE)*g.uniform(.7,1.3),.5,0)
        v,ff,uv,co,ir,m=M.out(); ct,st=np.cos(tw),np.sin(tw); v=np.stack([v[:,0]*ct-v[:,1]*st,v[:,0]*st+v[:,1]*ct,v[:,2]],1); o=mesh('foot%d'%sd,v,ff,uv,m,R,feather_attrs(co,ir),c=c); o.matrix_world=m4(np.stack([f,al*np.sign(np.cross(u,f)@al),u],1),P+al*np.sign(np.cross(u,f)@al)*sd*.0135-u*.0005+((u*.0021+f*.0035) if own and sd<0 else 0)); obs.append(o)
    return obs
def unit3(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
import pickle
from film_pose import pose
class Others:
    def __init__(s,R,c,frames,shot,hi=True):
        s.B=[]; L=[b for b in pickle.load(open(ROOT+'/build/birds.pkl','rb')) if b['shot']==shot]; FL=[b for b in L if b['kind']=='flock']; L=[b for b in L if b['kind']!='flock']; lin(); fl=None; s.G=[]; s.F=[]
        for i,b in enumerate(L):
            seed=b['seed']; w=[(sd,B.Wing(sd,seed=seed*3+sd,scale=1.12 if b['kind']=='fly' else 1.,broad=1.25 if b['kind']=='fly' else 1.)) for sd in (1,-1)]; W=[(sd,q,moving(f'bw{i}{sd}',q.pts(),q.f,q.uv,None,R[:1],feather_attrs(q.col,q.iri),c)) for sd,q in w]; ix={int(n):k for k,n in enumerate(b['fr'])}
            if b['kind']=='fly':
                if fl is None: M=B.body(seed=9,collar=False,tailspread=.62,tail=1.22,tailw=1.35); B.beak(M); fl=body_mesh('bb',M,R,c,slim=.72).data; bpy.data.objects.remove(bpy.data.objects['bb'])
                o=bpy.data.objects.new(f'bird{i}',fl); c.objects.link(o); q=None
                for n in frames:
                    if n in ix:
                        for k,dt in enumerate((-SH,0,SH)): q=key(o,m4(b['bR'][ix[n],k],b['bo'][ix[n],k]),n+dt,q)
                s.B.append((b,o,W,ix,None))
            else:
                M=B.body(seed=seed,tailspread=.12,puff=1.08); nb=M.n; B.beak(M); v,f,uv,co,ir,m=M.out(); o=moving(f'bird{i}',v,f,uv,m,R,feather_attrs(co,ir),c); h=(M.n-nb)//2; s.B.append((b,o,W,ix,(v,nb,h,B.neck_w(v))))
                hd,P=b['hd'][0,1],b['P']; feet_mesh(R,c,P,np.array([-np.sin(hd),np.cos(hd),0]),np.array([np.cos(hd),np.sin(hd),0]),seed=seed)
        if FL:
            M=B.body(seed=9,hi=False,collar=False,tailspread=.62,tail=1.22,tailw=1.35); B.beak(M,hi=False); lo=body_mesh('lo',M,R,c,slim=.72).data; bpy.data.objects.remove(bpy.data.objects['lo'])
            for k in range(7): s.G.append([(sd,q,moving(f'fw{k}{sd}',q.pts(),q.f,q.uv,None,R[:1],feather_attrs(q.col,q.iri),c)) for sd,q in ((1,B.Wing(1,seed=40+k,scale=1.12,broad=1.3)),(-1,B.Wing(-1,seed=60+k,scale=1.12,broad=1.3)))])
            for g in s.G:
                for _,_,o in g: o.hide_render=True
            for i,b in enumerate(FL):
                ix={int(n):k for k,n in enumerate(b['fr'])}; e=bpy.data.objects.new(f'fl{i}',lo); c.objects.link(e); ch=[]
                for sd,_,o in s.G[b['group']]: w=o.copy(); w.hide_render=False; w.parent=e; c.objects.link(w); ch.append(w)
                q=None
                for n in frames:
                    if n in ix:
                        for k,dt in enumerate((-SH,0,SH)): q=key(e,m4(b['bR'][ix[n],k],b['bo'][ix[n],k]),n+dt,q)
                s.F.append((e,ch,ix))
    def frame(s,n):
        for k,g in enumerate(s.G):
            t=n/24.; hz=8.2+.5*np.sin(k*2.3); am=float(np.clip(np.sin(t*(.9+.13*k)+k*1.7)*2.+1.2,0,1))
            for sd,q,o in g: ps=[pose((t+d/24.)*hz*6.283+k,am,0,0.) for d in (-SH,0,SH)]; [p_.update(twist=p_['twist']*.42) for p_ in ps]; setv(o,[q.pts(**p_) for p_ in ps])
        for e,ch,ix in s.F:
            for x in [e]+ch: x.hide_render=n not in ix
        for b,o,W,ix,P in s.B:
            on=n in ix; o.hide_render=not on
            for _,_,x in W: x.hide_render=not on
            if not on: continue
            j=ix[n]
            if P is None:
                for sd,q,x in W: setv(x,[q.pts(**pose(b['ph'][j,k],b['amp'][j,k],0,0.))@b['bR'][j,k].T+b['bo'][j,k] for k in range(3)])
            else:
                v,nb,h,w=P; V=[];Wv={1:[],-1:[]}
                for k in range(3):
                    r=B.look_mat1(b['hd'][j,k],b['bp'][j,k],0.); org=b['P']+np.array([0,0,.052])-r@np.array([-.004,0,-.030]); q=v.copy(); g=b['gape'][j,k]; hg=np.array([.1005,0,.029])
                    for a,sl in ((g*.28,slice(nb,nb+h)),(-g*.72,slice(nb+h,None))): c_,s_=np.cos(a),np.sin(a); z=q[sl]-hg; q[sl]=np.stack([z[:,0]*c_-z[:,2]*s_,z[:,1],z[:,0]*s_+z[:,2]*c_],1)+hg
                    q=B.turn_head(q,np.radians(b['yaw'][j,k]),np.radians(b['pit'][j,k])-b['bp'][j,k],np.radians(b['rol'][j,k]),w); V.append(q@r.T+org)
                    for sd,wg,_ in W: fw=B.folded(wg,sd); Wv[sd].append(B.turn_head(fw,np.radians(b['yaw'][j,k]),np.radians(b['pit'][j,k])-b['bp'][j,k],np.radians(b['rol'][j,k]))@r.T+org)
                setv(o,V); [setv(x,Wv[sd]) for sd,_,x in W]
