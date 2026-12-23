import bpy,numpy as np,os,sys
# AgX as a table: log2 grid in, display values out
R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); N=48; LO,HI=-13.,7.; g=2.**np.linspace(LO,HI,N); r,gg,b=np.meshgrid(g,g,g,indexing='ij'); a=np.stack([r,gg,b,np.ones_like(r)],-1).reshape(N*N,N,4).astype('f4')
im=bpy.data.images.new('l',N,N*N,float_buffer=True,alpha=True); im.pixels.foreach_set(a.ravel()); sc=bpy.context.scene; o={}
for k,l in (('mhc','AgX - Medium High Contrast'),('punchy','AgX - Punchy'),('base','AgX - Base Contrast')):
    sc.view_settings.view_transform='AgX'; sc.view_settings.look=l; sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_depth='16'; sc.render.image_settings.color_mode='RGB'; p=R+'/tmp/lut.png'; im.save_render(p,scene=sc); q=bpy.data.images.load(p); q.colorspace_settings.name='Non-Color'; x=np.empty(N*N*N*4,'f4'); q.pixels.foreach_get(x); o[k]=x.reshape(N,N,N,4)[...,:3].copy(); bpy.data.images.remove(q)
np.savez(R+'/build/agx.npz',lo=LO,hi=HI,**o); print('lut',o['mhc'][24,24,24],o['mhc'].min(),o['mhc'].max())
