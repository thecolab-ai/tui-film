"""The sky alone, for the frames of the new ending: blender -b -P shots/sky.py -- FRAMES OUTDIR [scale spp]"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../lib'))
from bl import *; from rig import TR,cam_rig; import night
A=sys.argv[sys.argv.index('--')+1:]; out=ROOT+'/'+A[1]; os.makedirs(out,exist_ok=True); fr=list(range(*[int(k) for k in A[0].split(':')])) if ':' in A[0] else [int(k) for k in A[0].split(',')]; fr=[n for n in fr if not os.path.exists(f'{out}/f{n:04d}.exr')]
if fr:
    reset(); sc=bpy.context.scene; settings(sc,1920,1080,int(A[3]) if len(A)>3 else 16,int(A[2]) if len(A)>2 else 100,exr=True); sc.cycles.use_denoising=False; night.sky_nodes(sc,cloud=.6,air=1.25,dust=.85); sc.render.film_transparent=False; sc.view_layers[0].use_pass_z=False; cam_rig(sc,fr)
    for n in fr: night.sky_at((n+.5)/24.); sc.frame_set(n); sc.render.filepath=f'{out}/.t{n}.exr'; bpy.ops.render.render(write_still=True); os.replace(sc.render.filepath,f'{out}/f{n:04d}.exr')
