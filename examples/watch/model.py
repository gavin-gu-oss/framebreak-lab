import bpy, math
from pathlib import Path
from mathutils import Vector
b=bpy; b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
def mat(name,rgb,metal=0,rough=.35):
    m=b.data.materials.new(name); m.diffuse_color=(*rgb,1); m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    for k,v in [('Base Color',(*rgb,1)),('Metallic',metal),('Roughness',rough)]: p.inputs[k].default_value=v
    return m
titan=mat('Brushed titanium',(.38,.42,.42),.86,.24); edge=mat('Polished silver',(.76,.8,.78),.93,.14)
dial=mat('Petrol enamel',(.012,.067,.070),.52,.29); dark=mat('Graphite rubber',(.017,.037,.039),.10,.47)
lume=mat('Ivory',(.92,.85,.63),.24,.27); amber=mat('Vermilion',(.95,.16,.045),.46,.25)
def finish(o,m,bevel):
    o.data.materials.append(m)
    if bevel:
        mod=o.modifiers.new('Machined bevel','BEVEL'); mod.width=bevel; mod.segments=3
        o.modifiers.new('Flat face normals','WEIGHTED_NORMAL')
    return o
def box(pos,dims,m,bev=.02,ang=0):
    b.ops.mesh.primitive_cube_add(size=1,location=pos); o=b.context.object;o.dimensions=dims;b.ops.object.transform_apply(location=False,rotation=False,scale=True);o.rotation_euler.z=ang;return finish(o,m,bev)
def cyl(x,y,z,r,h,m,bev=.025):
    b.ops.mesh.primitive_cylinder_add(vertices=128,radius=r,depth=h,location=(x,y,z));o=b.context.object;return finish(o,m,bev)
for sign in (-1,1):
    box((0,sign*1.53,-.09),(.92,1.35,.20),dark,.09)
    for i in range(13): box((0,sign*(1.04+i*.089),.015),(.80,.025,.014),titan,.006)
    for side in (-1,1): box((side*.50,sign*.89,-.02),(.17,.51,.27),titan,.065,side*sign*.10)
cyl(0,0,0,1.08,.37,titan,.065);cyl(0,0,.185,1.035,.085,edge,.025);cyl(0,0,.23,.971,.052,dial,.018)
cyl(0,0,.256,.822,.008,dial,.003)
for i in range(60):
    a=i*math.tau/60; r=.888 if i%5==0 else .922
    box((math.sin(a)*r,math.cos(a)*r,.266),(.043 if i%5==0 else .014,.123 if i%5==0 else .052,.012),lume if i%5==0 else titan,.003,-a)
def hand(a,l,w,z,m):
    a=math.radians(a); box((math.sin(a)*l*.42,math.cos(a)*l*.42,z),(w,l,.022),m,.009,-a)
hand(-54,.54,.073,.29,edge);hand(58,.82,.054,.315,lume);hand(175,.86,.018,.343,amber);cyl(0,0,.365,.052,.025,edge,.008)
def label(t,y,size):
    b.ops.object.text_add(location=(0,y,.269));o=b.context.object;o.data.body=t;o.data.size=size;o.data.space_character=1.20;o.data.align_x='CENTER';o.data.materials.append(lume)
label('M E R I D I A N',.40,.106);label('AUTOMATIC',-.40,.084); label('200 m',-.53,.072)
o=cyl(1.08,0,.0,.135,.23,titan,.01);o.rotation_euler.y=math.pi/2
for i in range(7):
    o=cyl(.99+i*.032,0,.0,.138,.009,edge,.002);o.rotation_euler.y=math.pi/2
def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
def light(pos,power,size,rgb):
    b.ops.object.light_add(type='AREA',location=pos);o=b.context.object;o.data.energy=power;o.data.shape='DISK';o.data.size=size;o.data.color=rgb;aim(o,(0,0,0))
light((-3,3,6),650,5,(1,.91,.78));light((3,-2,3),440,3,(.68,.85,1));light((-3,-4,2),320,2,(1,.62,.43))
b.ops.object.camera_add(location=(3.0,-4.0,9));cam=b.context.object;aim(cam,(0,0,0));cam.data.type='ORTHO';cam.data.ortho_scale=4.65;s.camera=cam
s.world=b.data.worlds.new('Studio');s.world.color=(.35,.35,.35)
s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=False;s.render.film_transparent=True
s.render.resolution_x=900;s.render.resolution_y=900;s.render.resolution_percentage=100;s.render.image_settings.color_mode='RGBA'
s.render.filepath=str(Path(__file__).resolve().with_name('watch.png'));b.ops.render.render(write_still=True)
