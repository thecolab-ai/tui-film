"""Whangamatā: sky, air, terrain, sand, dune grass, sea, tree row."""
from bl import *; from mats_poh import *; import sea as SEA
E0,N1=1852500,5882500; OX,OY=1855340,5878600
def sunv(az,el): a,e=math.radians(az),math.radians(el); return np.array([math.sin(a)*math.cos(e),math.cos(a)*math.cos(e),math.sin(e)])
class Look: pass
def look(sc,el=4.,az=118.,cloud=.5,base=(.30,.36,.44),warm=(1.,.52,.24),beta=1/9000.,sky=1.,low=None,cw=(1.,.45,.22),cc=(.36,.36,.46),disc=True,air=2.,dust=1.5,twilight=0.):
    """World + haze. el: sun height in degrees; below 0 the disc is gone and only the band of dawn is left."""
    L=Look(); L.sun=sunv(az,el); L.h=sunv(az,0)
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes.clear(); g=G(w.node_tree); q=g.n('ShaderNodeTexSky',None); q.sun_elevation=math.radians(el); q.sun_rotation=math.radians(az); q.sun_disc=disc and el>-.5; q.sun_size=math.radians(.6); q.air_density=air; 
    for a in ('aerosol_density','dust_density'):
        if hasattr(q,a): setattr(q,a,dust)
    q.altitude=5; S_=S(g,q.outputs[0]); d=g.n('ShaderNodeTexCoord',0); x,y,z=g.xyz(d); lp=g.n('ShaderNodeLightPath',0)
    cs=g.vm('DOT_PRODUCT',d,tuple(L.sun)).max(0.); hs=g.vm('DOT_PRODUCT',g.vm('NORMALIZE',g.vec(x,y,0.)),tuple(L.h)); pr=(hs*.5+.5)
    col=g.vm('SCALE',S_,sc=sky)
    if twilight:                                     # band of dawn over the sea, blue above
        t=g.ramp((z*1.6+.0).sat(),[(0,(.95,.30,.09)),(.05,(.80,.34,.16)),(.13,(.42,.30,.27)),(.26,(.17,.22,.32)),(.55,(.09,.135,.25)),(1,(.050,.080,.17))]); t2=g.ramp((z*1.6).sat(),[(0,(.12,.15,.22)),(.2,(.10,.13,.22)),(1,(.045,.070,.15))]); col=g.vm('ADD',g.vm('SCALE',col,sc=.0),g.vm('SCALE',g.mix((pr**7.),t2,t),sc=twilight))
    # high thin cloud and a few low bars near the horizon, lit from under
    zz=z.max(0.)+.10; p=g.vec(x/zz,y/zz,0.); wv=g.noise(g.vm('SCALE',p,sc=.5),1.,3,out=1); p2=g.vm('ADD',g.vm('MULTIPLY',g.n('ShaderNodeVectorRotate',0,{'rotation_type':'Z_AXIS'},Vector=p,Angle=.65),(.55,1.7,1.)),g.vm('SCALE',wv,sc=.7)); n=g.noise(p2,1.05,9,.62); n2=g.noise(g.vm('SCALE',p2,sc=.33),1.,3)
    dn=g.ss(.60-cloud*.18,.86-cloud*.12,n+(n2-.5)*.7)*g.ss(-.005,.05,z)*g.ss(.95,.45,z,0.,1.)
    bar=g.noise(g.vec(g.math('ARCTAN2',y,x)*2.2,z*26.,3.),1.6,7,.58); db=g.ss(.56,.70,bar)*g.ss(.004,.03,z)*g.ss(.19,.07,z)*cloud*1.3
    lit=(pr**3.)*g.ss(.7,.0,z,.0,1.); cl=g.mix(lit,cc,cw); cl=g.vm('ADD',cl,g.vm('SCALE',cw,sc=(cs**24.)*1.6)); lum=1. if low is None else low
    col=g.mix((dn*.55).sat(),col,g.vm('SCALE',cl,sc=lum)); col=g.mix((db*.8).sat(),col,g.vm('SCALE',g.mix(lit*.75,g.vm('SCALE',cc,sc=.55),cw),sc=lum*.8))
    hz=g.ss(.045,.0,z); hc=g.vm('ADD',g.vm('SCALE',base,sc=lum),g.vm('SCALE',warm,sc=((hs.max(0.))**10.)*.55*lum)); col=g.mix(hz*.55,col,hc)
    gr=g.ss(.0,-.02,z); col=g.mix(gr,col,g.vm('SCALE',base,sc=.35*lum))
    bg=g.n('ShaderNodeBackground',0,{},Color=col,Strength=1.); o=g.t.nodes.new('ShaderNodeOutputWorld'); g.t.links.new(bg.k,o.inputs[0]); w.cycles.sampling_method='MANUAL'; w.cycles.sample_map_resolution=2048
    # air as a node group on every material
    G_=bpy.data.node_groups.new('haze','ShaderNodeTree'); G_.interface.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader'); G_.interface.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader'); h=G(G_); gi=h.n('NodeGroupInput',0); lpn=h.n('ShaderNodeLightPath',None); cam=S(h,lpn.outputs['Is Camera Ray']); rl=S(h,lpn.outputs['Ray Length']); ps=h.pos()
    f=cam*(1.-h.math('EXPONENT',(rl*-beta))); inc=h.n('ShaderNodeNewGeometry',4); c=(h.vm('DOT_PRODUCT',inc,tuple(-L.sun))).max(0.); e=h.vm('ADD',h.vm('SCALE',base,sc=lum),h.vm('SCALE',warm,sc=((c**5.)*.30+(c**60.)*.8)*lum)); em=h.n('ShaderNodeEmission',0,{},Color=e,Strength=1.); go=h.t.nodes.new('NodeGroupOutput'); h.t.links.new(h.mixs(f,gi,em).k,go.inputs[0])
    def hz_(gg,sh): q=gg.t.nodes.new('ShaderNodeGroup'); q.node_tree=G_; gg.t.links.new(sh.k,q.inputs[0]); return S(gg,q.outputs[0])
    HAZE[0]=hz_; sc.cycles.volume_bounces=0; return L
# ------------------------------------------------------------------ ground
def land_mats():
    m,g=mat('far'); p=g.pos(); x,y,z=g.xyz(p); im=bpy.data.images.load(GEO+'ortho.jpg'); uv=g.vec((x+OX-E0)/8000.,(y+OY-(N1-8000))/8000.,0.); town=g.ss(-300.,-360.,y)*g.ss(900.,840.,x); rk=g.ss(.62,.36,g.xyz(g.n('ShaderNodeNewGeometry',1))[2]); t=g.n('ShaderNodeTexImage',None,{'image':im,'interpolation':'Cubic'}); g.put(t.inputs[0],uv); c=S(g,t.outputs[0]); c=g.n('ShaderNodeGamma',0,{},Color=c,Gamma=1.05)
    r_,g_,b_=g.xyz(c); gn=g.ss(.0,.018,g_-r_*.98); n=g.noise(p,.35,6,.7); n2=g.noise(p,.06,4); c=g.mix(gn*.5,c,g.mix(n,(.018,.030,.012),(.060,.080,.030)))
    bl=gn*g.ss(.50,.60,g.noise(p,.045,5,.6))*g.ss(60.,20.,z); c=g.mix(bl*.30,c,(.20,.012,.018))
    rn=g.noise(g.vm('MULTIPLY',p,(1.,1.,.35)),.22,8,.68); c=g.mix(rk*.8,c,g.mix(rn,(.050,.040,.032),(.21,.175,.14))); c=g.mix(town*g.ss(1.5,3.5,z)*.88,c,g.mix(rn,(.018,.026,.016),(.050,.060,.036))); finish(g,g.bsdf(Base_Color=c,Roughness=.9,Specular_IOR_Level=.2,Normal=g.bump(rn*2.+n*.5+g.noise(g.vm('MULTIPLY',p,(.25,.25,2.2)),.35,6,.65)*1.4*rk,rk*4.5+.4,1.))); far=m
    m,g=mat('ground'); p=g.pos(); x,y,z=g.xyz(p); n1=g.noise(p,.9,5,.6); n2=g.noise(p,7.,5,.65); n3=g.noise(p,60.,4,.7); n4=g.noise(p,900.,2,.6); big=g.noise(p,.12,4)
    dry=g.mix(n3*.6+n4*.4,(.27,.215,.155),(.66,.56,.43)); dry=g.mix(g.ss(.55,.7,n1)*.4,dry,(.33,.26,.19)); wl=z+(n1-.5)*.35+(big-.5)*.5; wet=g.ss(1.75,1.15,wl); vw=g.ss(1.05,.35,wl+(g.noise(p,.8,3)-.5)*.07)
    c=g.mix(wet*.92,dry,g.mix(n3,(.085,.068,.052),(.135,.110,.084))); veg=g.ss(2.9,3.7,z+(g.noise(p,.35,5,.65)-.5)*3.4)
    soil=g.mix(n2,(.055,.042,.026),(.17,.135,.08)); soil=g.mix(g.ss(.45,.62,g.noise(p,3.,5,.7)),soil,g.mix(n3,(.035,.055,.018),(.075,.095,.035))); c=g.mix(veg,c,soil)
    # stamens fallen under the trees, lying in drifts
    red=g.attr('red'); st=g.ss(.60,.68,g.noise(g.vm('MULTIPLY',p,(1.,1.,.2)),46.,6,.78)*.75+g.noise(p,2.2,4,.6)*.35+(red-.5)*.16)*g.ss(.02,.5,red); c=g.mix(st*.45,c,g.mix(n3,(.12,.006,.020),(.26,.014,.045)))
    rip=g.n('ShaderNodeTexWave',1,{'wave_type':'BANDS','bands_direction':'X'},Vector=g.vm('ADD',p,g.vm('SCALE',g.noise(p,1.4,3,out=1),sc=.55)),Scale=3.9,Distortion=2.4,Detail=2.)
    foot=g.n('ShaderNodeTexVoronoi',0,{'feature':'SMOOTH_F1'},Vector=g.vm('MULTIPLY',p,(1.,1.,.0)),Scale=2.3,Smoothness=.35); fd=g.ss(.30,.05,foot)*g.ss(.45,.6,g.noise(p,.25,3))*(1.-wet)*(1.-veg)
    swl=g.noise(g.vm('MULTIPLY',p,(.9,.35,1.)),1.1,3); fil=g.n('ShaderNodeTexWave',1,{'wave_type':'BANDS','bands_direction':'X'},Vector=g.vm('ADD',p,g.vm('SCALE',g.noise(p,2.2,3,out=1),sc=.4)),Scale=5.5,Distortion=2.2,Detail=2.); hgt=(swl*.045*wet+fil*.0042*wet*(1.-vw*.6)+rip*.0065*(1.-wet)*g.ss(.42,.6,g.noise(p,.55,4))+n2*.02*(1.-wet*.8)+n3*.006*(1.-vw*.7)+n4*.0012-fd*.035)
    finish(g,g.bsdf(Base_Color=c,Roughness=g.mix(vw,g.mix(wet,(.95,)*3,(.42,)*3),(.065,)*3),Specular_IOR_Level=g.mix(wet,(.2,)*3,(.55,)*3),Normal=g.bump(hgt,1.,.8))); return far,m
def bush(c):
    d=np.load(GEO+'bush.npz'); g_=np.random.default_rng(4); m,g=mat('bush'); r=g.attr('rnd'); ir=g.n('ShaderNodeObjectInfo',5); k=g.ramp((r*.45+ir*.55),[(0,(.006,.013,.007)),(.5,(.014,.030,.012)),(.85,(.030,.052,.018)),(.93,(.050,.062,.025)),(1,(.16,.008,.022))]); finish(g,g.mixs(.12,g.bsdf(Base_Color=k,Roughness=.7,Specular_IOR_Level=.12),g.n('ShaderNodeBsdfTranslucent',0,{},Color=(.03,.07,.015)))); q=bpy.data.collections.new('bushes'); [npz(f'bush{b}',[m],q) for b in range(4)]; n=len(d['p']); N=np.stack([g_.normal(0,.12,n),g_.normal(0,.12,n),np.ones(n)],1); scatter('bush_g',d['p'],N,np.zeros(n,int),g_.uniform(0,6.28,n),d['s'],[q],c,wind=0.)
def near_z():
    d=np.load(GEO+'land_near.npz'); x0,y0=float(d['xs'][0]),float(d['ys'][0]); Z=d['Z']; return lambda x,y: SEA.bil(Z,x0,y0,np.asarray(x,float),np.asarray(y,float),.4)
def land(c,trees=()):
    far,gr=land_mats(); d=np.load(GEO+'land_far.npz'); mesh('far',d['v'],d['f'],mats=[far],c=c); d=np.load(GEO+'land_near.npz'); X,Y=np.meshgrid(d['xs'],d['ys']); v=np.stack([X,Y,d['Z']],-1).reshape(-1,3); h,w=X.shape; i,j=np.meshgrid(np.arange(h-1),np.arange(w-1),indexing='ij'); f=np.stack([i*w+j,i*w+j+1,(i+1)*w+j+1,(i+1)*w+j],-1).reshape(-1,4)
    red=np.zeros(len(v))
    for t,x,y,r,s,_ in trees: q=np.hypot(v[:,0]-x-1.5,v[:,1]-y); red=np.maximum(red,np.clip(1.15-q/({'tA':7.5,'tB':5.5,'tC':6.5}[t]*s),0,1))
    return mesh('near',v,f,mats=[gr],attrs={'red':red},c=c)
def tuft(rng,n,L,spread,w,droop):
    V=[];F=[];A=[]
    for k in range(n):
        a=rng.uniform(0,6.283); l=L*rng.uniform(.55,1.1); lean=spread*rng.random()**.7; d=np.array([np.cos(a),np.sin(a),0]); s=np.array([-np.sin(a),np.cos(a),0]); t=np.linspace(0,1,6)[:,None]; p=d*(.05*L*rng.random()+l*(lean*t+droop*t**2.5*.5))+np.array([0,0,1])*l*(t*np.sqrt(max(0.,1-lean**2*.6))-droop*t**3*.55); ww=w*np.array([1,1,.9,.7,.45,.05])[:,None]*.5*rng.uniform(.7,1.2); o=len(V)*12; V.append(np.concatenate([p-s*ww,p+s*ww])); F.append(np.array([[i,i+1,i+7,i+6] for i in range(5)])+o); A.append(np.full(12,rng.random()))
    v=np.concatenate(V); return v,np.concatenate(F),np.stack([np.tile(np.tile(np.linspace(0,1,6),2),n),np.zeros(len(v))],1),np.concatenate(A)
def grass(c,mask=None,dens=1.,box=(-70,46,-120,120),short=(-30,8,-40,40)):
    z=near_z(); rng=np.random.default_rng(12); m,g=mat('grass'); r=g.attr('rnd'); ir=g.n('ShaderNodeObjectInfo',5); u,_,_=g.xyz(g.uv()); k=g.ramp(r*.5+ir*.5,[(0,(.040,.075,.022)),(.45,(.085,.130,.038)),(.8,(.18,.20,.080)),(1,(.38,.33,.19))]); k=g.mix(g.ss(.6,1.,u)*.35,k,(.36,.31,.17)); finish(g,g.mixs(.3,g.bsdf(Base_Color=k,Roughness=.55,Specular_IOR_Level=.35),g.n('ShaderNodeBsdfTranslucent',0,{},Color=k)))
    cols=[]
    for nm,par in (('dune',[(46,.62,.62,.0055,.8),(34,.50,.8,.005,1.),(60,.7,.45,.006,.7)]),('turf',[(26,.085,.8,.0045,.6),(34,.11,.7,.0045,.5),(18,.06,.95,.004,.3)])):
        q=bpy.data.collections.new(nm); cols.append(q)
        for i,a in enumerate(par): v,f,uv,at=tuft(rng,*a); mesh(f'{nm}{i}',v,f,uv,None,[m],{'rnd':at},c=q)
    from geo_noise import vn
    n=int(26000*dens); x=rng.uniform(box[0],box[1],n); y=rng.uniform(box[2],box[3],n); h=z(x,y); d=vn(x,y,9.,1)+.6*vn(x,y,2.4,2)+np.clip((h-3.2)*.45,-1.5,.9)-np.clip((x-34)/10,0,2); ok=(d>.35)&(h>2.3); 
    if mask is not None: ok&=mask(x,y,0)
    x,y,h=x[ok],y[ok],h[ok]; up=np.stack([rng.normal(0,.18,len(x))+.12,rng.normal(0,.18,len(x)),np.ones(len(x))],1); scatter('dune_g',np.stack([x,y,h-.02],1),up,np.zeros(len(x),int),rng.uniform(0,6.28,len(x)),rng.uniform(.6,1.35,len(x)),[cols[0]],c,wind=.10)
    if short:
        n=int(170000*dens); x=rng.uniform(short[0],short[1],n); y=rng.uniform(short[2],short[3],n); h=z(x,y); d=vn(x,y,3.,5)+.5*vn(x,y,.8,6); ok=(d>-.55)&(h>2.9)
        if mask is not None: ok&=mask(x,y,1)
        x,y,h=x[ok],y[ok],h[ok]; up=np.stack([rng.normal(0,.2,len(x)),rng.normal(0,.2,len(x)),np.ones(len(x))],1); scatter('turf_g',np.stack([x,y,h-.005],1),up,np.zeros(len(x),int),rng.uniform(0,6.28,len(x)),rng.uniform(.7,1.5,len(x)),[cols[1]],c,wind=.0)
# ------------------------------------------------------------------ sea
def sea(c,**k):
    S_=SEA.Sea(**k); m,g=mat('sea'); p=g.pos(); x,y,z=g.xyz(p); foam=g.attr('foam'); dep=g.attr('dep'); T=g.n('ShaderNodeValue',None); T.name='time'; tm=S(g,T.outputs[0]); rl=S(g,g.n('ShaderNodeLightPath',None).outputs['Ray Length'])
    q=g.vm('ADD',p,g.vec(tm*-.35,tm*.10,0.)); n1=g.noise(q,.55,4,.55,.3,dim='4D',w=tm*.25); n2=g.noise(g.vm('MULTIPLY',q,(1.,.6,1.)),3.2,4,.6,.4,dim='4D',w=tm*.7); n3=g.noise(q,17.,3,.6,dim='4D',w=tm*1.6); f1=g.ss(1500.,150.,rl); f2=g.ss(220.,25.,rl); f3=g.ss(40.,5.,rl)
    gust=g.noise(g.vm('MULTIPLY',p,(1.,.35,1.)),.011,4,.6); h=n1*.10*(f1*.75+.25)*(gust*.9+.5)+n2*.024*f2*(gust*1.2+.35)+n3*.0035*f3; calm=g.ss(.0,1.2,dep)
    col=g.mix(g.ss(0.,5.,dep),(.050,.070,.055),(.006,.030,.036)); col=g.mix(g.ss(5.,13.,dep),col,(.003,.016,.026)); pat=g.n('ShaderNodeTexVoronoi',0,{'feature':'DISTANCE_TO_EDGE'},Vector=g.vm('ADD',g.vm('ADD',p,g.vec(tm*-.25,0.,0.)),g.vm('SCALE',g.noise(p,1.7,4,out=1),sc=.9)),Scale=1.5); lace=g.ss(.30,.02,pat); fb=g.noise(g.vm('ADD',p,g.vec(tm*-.3,0.,0.)),4.5,7,.72)
    a=g.ss(.86,1.02,foam*1.10+(fb-.5)*.95*g.ss(1.05,.6,foam)+(lace-.55)*.55*g.ss(1.02,.3,foam)); bub=g.noise(p,55.,4,.7); W=g.bsdf(Base_Color=g.mix(bub*.5+fb*.4,(.60,.64,.66),(.88,.89,.89)),Roughness=.75,Normal=g.bump(fb*.05+bub*.006,1.,.7),Subsurface_Weight=0.)
    e=g.attr('edge'); q3=g.vec(x,y,0.); w1=g.noise(q3,2.6,3)*.42+g.noise(q3,11.,4,.65)*.20; fr=g.ss(.0,.012,e)*g.ss(.02,-.04,e-w1*.72+.13)*g.ss(.30,.52,g.noise(q3,4.2,5,.75)+g.ss(.10,.0,e)*.22); l2=g.ss(.078,.0,g.n('ShaderNodeTexVoronoi',0,{'feature':'DISTANCE_TO_EDGE'},Vector=g.vm('ADD',q3,g.vm('SCALE',g.noise(q3,2.1,4,out=1),sc=.55)),Scale=2.6)-(g.noise(q3,7.,4,.7)-.5)*.16); tr=l2*g.ss(2.6,.25,e+(g.noise(q3,.9,3)-.5)*2.)*g.ss(.0,.05,e)*.55; a=a.max(fr*.96).max(tr*g.ss(.42,.56,g.noise(q3,24.,3,.6)))
    A=g.bsdf(Base_Color=col,Roughness=g.ss(30.,2500.,rl,.035,.20),IOR=1.333,Specular_IOR_Level=.5,Normal=g.bump(h*(calm*.85+.15),1.,1.)); finish(g,g.mixs(a,A,W))
    v=np.stack([S_.X,S_.Y,0*S_.X],1); o=mesh('sea',v,S_.f,mats=[m],attrs={'foam':0*S_.X,'edge':0*S_.X+20,'dep':np.clip(-S_.sand,0,40)},c=c); S_.ob=o; S_.tn=T; return S_
def sea_time(S_,t):
    z,f=S_.eval(t); me=S_.ob.data; v=np.stack([S_.X,S_.Y,z],1).astype('f4'); me.vertices.foreach_set('co',v.ravel()); me.attributes['foam'].data.foreach_set('value',f.astype('f4')); me.attributes['edge'].data.foreach_set('value',S_.edge.astype('f4')); me.update(); S_.tn.outputs[0].default_value=t
# ------------------------------------------------------------------ trees
from world_row import ROW
def trees(c,M_,cols,row=ROW,detail=None,wind=.05,only=None):
    z=near_z(); far={}
    for i,(t,x,y,r,s,d) in enumerate(row):
        if detail is not None: d=i in detail
        if only is not None and i not in only: continue
        h=float(z(x,y))-.12; R=np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]])
        nm=t+('_wood' if d else '_far')
        if d or True:
            for k in ([t+'_wood'] if d else [t+'_wood',t+'_far']):
                if k not in far: far[k]=npz(k,M_).data
                o=bpy.data.objects.new(f'{k}{i}',far[k]); c.objects.link(o); o.location=(x,y,h); o.rotation_euler=(0,0,r); o.scale=(s,)*3
        if d: q=np.load(GEO+t+'_shoots.npz'); keep=mask_shoots(q,i); scatter(f'sh{i}',(q['p']*s)@R.T+[x,y,h],q['n']@R.T,q['k'],q['spin'],q['s']*s,cols,c,wind=wind)
def mask_shoots(q,i): return slice(None)

def debris(c,box=(20,56,-130,20),n=11000):
    """what the tide leaves: shells, sticks, ribbons of weed, fallen stamens; thickest along the last high-water lines"""
    z=near_z(); g=np.random.default_rng(31); col=[]; q=bpy.data.collections.new('wrack'); col.append(q)
    ms,gg=mat('shell'); ir=gg.n('ShaderNodeObjectInfo',5); u,v,_=gg.xyz(gg.uv()); w=gg.n('ShaderNodeTexWave',1,{},Vector=gg.vec(u,0.,0.),Scale=9.,Distortion=1.); cc=gg.ramp(ir,[(0,(.62,.56,.48)),(.4,(.72,.66,.60)),(.7,(.42,.27,.18)),(1,(.30,.30,.33))]); finish(gg,gg.bsdf(Base_Color=gg.mix(w*.4,cc,(.25,.18,.13)),Roughness=.4,Normal=gg.bump(w,.001,.6)))
    mw,gg=mat('weed'); finish(gg,gg.bsdf(Base_Color=(.035,.022,.008),Roughness=.28)); mk,gg=mat('stick'); finish(gg,gg.bsdf(Base_Color=gg.mix(gg.noise(gg.pos(),60.,4),(.10,.075,.05),(.26,.22,.17)),Roughness=.85))
    import bird as BB
    for k in range(4):
        a=np.linspace(0,np.pi,15); r=np.linspace(0,1,8); s_=g.uniform(.012,.024); X=np.array([[s_*(1.1*rr*np.cos(t)),s_*(1.25*rr*np.sin(t)),s_*.42*(1-rr**2)*(1+.05*np.cos(t*18))] for rr in r for t in a]); i,j=np.meshgrid(np.arange(7),np.arange(14),indexing='ij'); mesh(f'shell{k}',X,np.stack([i*15+j,(i+1)*15+j,(i+1)*15+j+1,i*15+j+1],-1).reshape(-1,4),np.stack([np.repeat(r,15),np.tile(a/np.pi,8)],1),None,[ms],c=q)
    for k in range(4):
        L=g.uniform(.08,.26); t=np.linspace(0,1,22); p=np.stack([L*t,.10*L*np.cumsum(g.normal(0,1,22))/3,.006+.010*np.abs(np.sin(t*9+k))],1); d=.010*np.sin(np.pi*t)**.5; V=np.concatenate([p+np.stack([0*t,d,0*t+.002],1),p-np.stack([0*t,d,0*t],1)]); mesh(f'weed{k}',V,[[i,i+1,i+23,i+22] for i in range(21)],None,None,[mw],c=q)
    for k in range(3): L=g.uniform(.06,.22); t=np.linspace(0,1,8); v,f=BB.tube(np.stack([L*t,.05*L*np.sin(t*4),.004+0*t],1),np.linspace(.0045,.0025,8),7); mesh(f'stick{k}',v,f,None,None,[mk],c=q)
    x=g.uniform(box[0],box[1],n*9); y=g.uniform(box[2],box[3],n*9); h=z(x,y); wv=.22*np.sin(y*.19)+.13*np.sin(y*.43+1); pr=.9*np.exp(-((h-1.42-wv)/.09)**2)+.5*np.exp(-((h-1.0-wv*.8)/.06)**2)+.035*(h>.1)*(h<2.6); k=g.random(len(x))<pr*.55; x,y,h=x[k][:n],y[k][:n],h[k][:n]; N=np.stack([g.normal(0,.12,len(x)),g.normal(0,.12,len(x)),np.ones(len(x))],1); print('debris',len(x)); scatter('wrack_g',np.stack([x,y,h],1),N,np.zeros(len(x),int),g.uniform(0,6.28,len(x)),g.uniform(.6,1.5,len(x)),[q],c,wind=0.)
