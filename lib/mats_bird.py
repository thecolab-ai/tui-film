from bl import *
def bird_mats():
    R=[]; m,g=mat('feather'); c=g.attr('col',0); ir=g.attr('iri'); u,v,_=g.xyz(g.uv()); fac=g.n('ShaderNodeLayerWeight',1,{},Blend=.5); r=g.n('ShaderNodeNewGeometry',7)
    shaft=g.ss(.045,.0,(v-.47).abs()); barb=g.n('ShaderNodeTexWave',1,{'wave_type':'BANDS','bands_direction':'X'},Vector=g.vec(u*1.+(v-.47).abs()*-.75,0.,0.),Scale=22.,Distortion=.8,Detail=2.); sp=g.noise(g.vec(u*3.,v*30.,r*20.),1.,3)
    hue=(fac+(sp-.5)*.35+(r-.5)*.42).sat(); sh=g.ramp(hue,[(0,(.003,.100,.062)),(.25,(.003,.120,.110)),(.5,(.003,.090,.190)),(.8,(.010,.040,.190)),(1,(.03,.015,.11))]); N=g.bump(barb*.5+shaft*.8+sp*.4,.0006,.55)
    base=g.mix(shaft*.5,c,(.006,.006,.007)); base=g.vm('SCALE',base,sc=(barb*.3+.75)); D=g.bsdf(Base_Color=base,Roughness=.72,Specular_IOR_Level=.12,Normal=N,Sheen_Weight=.0); I=g.n('ShaderNodeBsdfAnisotropic',0,{},Color=sh,Roughness=.40,Normal=N); fr=g.mixs((ir*.42*(barb*.3+.7)*(1.-g.n('ShaderNodeNewGeometry',6)*.92)).sat(),D,I)
    t=g.n('ShaderNodeBsdfTranslucent',0,{},Color=(.018,.016,.014)); fr=g.mixs(.05,fr,t)
    ed=((v-.5).abs()*2.).max(g.ss(.55,1.,u)*.98); fray=g.noise(g.vec(u*46.+(v-.47).abs()*-34.,v*2.,r*31.),1.,3,.7); al=g.ss(.0,.22,(1.-ed)-(fray-.42)*.55); fr=g.mixs(al,g.n('ShaderNodeBsdfTransparent',0),fr); finish(g,fr); R.append(m)
    m,g=mat('horn'); p=g.n('ShaderNodeTexCoord',3); n=g.noise(g.vm('MULTIPLY',p,(90.,600.,600.)),1.,4); finish(g,g.bsdf(Base_Color=g.mix(n,(.010,.010,.011),(.030,.028,.029)),Roughness=.40,Specular_IOR_Level=.35,Normal=g.bump(n,.0004,.35))); R.append(m)
    m,g=mat('skin'); u,v,_=g.xyz(g.uv()); fr=g.math('FRACT',u); pl=g.ss(.0,.16,fr)*g.ss(1.,.9,fr); n=g.noise(g.vec(u*2.,v*7.,0.),1.5,4); c=g.mix(n,(.020,.019,.021),(.060,.052,.050)); c=g.mix(pl,(.10,.085,.075),c); finish(g,g.bsdf(Base_Color=c,Roughness=.42,Specular_IOR_Level=.5,Normal=g.bump(pl+n*.35,.0005,.8))); R.append(m)
    m,g=mat('white'); finish(g,g.mixs(.35,g.bsdf(Base_Color=(.80,.81,.80),Roughness=.6,Sheen_Weight=.3),g.n('ShaderNodeBsdfTranslucent',0,{},Color=(.8,.8,.78)))); R.append(m)
    m,g=mat('eye'); u,_,_=g.xyz(g.uv()); c=g.ramp(u,[(0,(.001,.001,.001)),(.235,(.001,.001,.001)),(.255,(.050,.017,.008)),(.36,(.085,.030,.014)),(.42,(.015,.007,.005)),(1,(.006,.005,.005))]); finish(g,g.bsdf(Base_Color=c,Roughness=.3,Coat_Weight=.7,Coat_Roughness=.02,Specular_IOR_Level=.4)); R.append(m)
    m,g=mat('glint'); g.haze=False; g.surface(g.n('ShaderNodeEmission',0,{},Color=(1.,.93,.82),Strength=1.3)); m.cycles.emission_sampling='NONE'; R.append(m)
    return R
