"""Build a deterministic diffuse scene. Run in Blender with -- output-directory."""
import sys, math, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity_heldout as f
import bpy
from mathutils import Vector
from math import sin,cos,pi
out=Path(sys.argv[sys.argv.index('--')+1])
s=f.reset()
f.CLASSES={1:'paving',2:'screen',3:'drums',4:'sill',5:'red_tiles',6:'amber_tiles',7:'green_tiles',8:'fin',9:'blue_tiles',10:'beacon',12:'teal_tiles',13:'arches',16:'slats'}
def block(name,size,k,pos,angle=0,group=None):
    return f.obj(name,f.box(*size),k,loc=pos,rot=(0,0,angle),collection=group)
block('quay',(13,10,.3),1,(0,0,-.3))
block('rear',(13,.22,3.7),2,(0,4.95,0))
block('left',(.21,9.6,2.25),2,(-6.4,0,0))
for i in range(5):
    x=-4.8+2.3*i
    y=2.72+.16*sin(2*i)
    block('step',(2.19,1.56,.24+.15*i),4,(x,y,.001))
    for j in (-1,1):
        block('column',(.20,.33,2.95-.15*i),13,(x+j*.92,y,.241+.15*i))
    block('lintel',(2.11,.39,.18),13,(x,y,3.192))
    for j in range(4):
        block('louver',(.075,.49,1.48),16,(x-.56+.37*j,y,1.71),.18*i+.26)
for k in (5,6,7,9,12):
    c=f.stash('assembly%d'%k)
    f.obj('base',f.cylinder(.33,.21,9),3,collection=c)
    block('tile',(.49,.36,.67),k,(0,0,.211),.14,c)
    f.obj('cap',f.cone(.335,.36,8),k,loc=(0,0,.882),collection=c)
    for j in range(5):
        t=2*pi*(j*5+[5,6,7,9,12].index(k))/25
        x=3.65*cos(t);y=1.98*sin(t)-.66
        sc=.78+.19*cos(5*t)
        e=f.empty('pod',loc=(x,y,.001),rot=(0,0,t+.26),scale=(sc,sc,.72+.43*sin(3*t)**2))
        e.instance_type,e.instance_collection='COLLECTION',c
for j in range(12):
    t=j*pi/6
    block('fin',(.63,.055,.78+.08*j),8,(1.07*cos(t),1.07*sin(t)-.66,.003),t+.6)
f.obj('core',f.cylinder(.50,1.37,12),10,loc=(0,-.66,.001))
f.obj('crown',f.ico(.52),6,loc=(0,-.66,1.92))
f.point('key',(-3.7,-3.4,6.2),1420,(1,.79,.62))
f.point('fill',(4.2,-.75,3.55),530,(.5,.71,1))
f.point('back',(-1.7,3.68,2.48),150,(.96,.67,.38))
w=bpy.data.worlds.new('ambient')
w.use_nodes=True
bg=w.node_tree.nodes['Background']
bg.inputs['Color'].default_value=(.12,.16,.22,1)
bg.inputs['Strength'].default_value=.65
s.world=w
cd=bpy.data.cameras.new('camera')
cd.lens=34
cam=bpy.data.objects.new('camera',cd)
cam.location=(4.6,-10.3,5.7)
cam.rotation_euler=(Vector((0,.05,1.02))-cam.location).to_track_quat('-Z','Y').to_euler()
s.collection.objects.link(cam)
s.camera=cam
bpy.ops.wm.save_as_mainfile(filepath=str(out/'sampler.blend'),compress=False)
(out/'sampler.classes.json').write_text(json.dumps(f.CLASSES))
