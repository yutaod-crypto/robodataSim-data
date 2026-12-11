"""Locally authored hollow, graspable boba service props, in metres.

No downloaded meshes or textures. Cup capacity uses the actual polygonal cavity.
"""
from pathlib import Path
import json
import math
import xml.etree.ElementTree as E
import numpy as np

ROOT = Path(__file__).resolve().parent
N = 32
R0, R1, FLOOR = .024, .030, .004
AREA_FACTOR = N / 2 * math.sin(2 * math.pi / N)
CUP_H = 150e-6 / (AREA_FACTOR * (R0*R0 + R0*R1 + R1*R1) / 3)

def volume_ml(height):
    h = np.clip(height, 0, CUP_H)
    k = (R1-R0) / CUP_H
    return float(AREA_FACTOR * (R0*R0*h + R0*k*h*h + k*k*h**3/3) * 1e6)

def height_for_ml(amount):
    lo, hi = 0., CUP_H
    for _ in range(60):
        mid = (lo+hi)/2
        if volume_ml(mid) < amount: lo = mid
        else: hi = mid
    return (lo+hi)/2

def vec(x): return ' '.join(f'{v:.9g}' for v in x)

def base(name):
    root = E.Element('mujoco', model=name)
    E.SubElement(root, 'compiler', angle='radian', autolimits='true')
    asset = E.SubElement(root, 'asset')
    body = E.SubElement(E.SubElement(E.SubElement(root, 'worldbody'), 'body'), 'body', name='object')
    return root, asset, body

def geom(body, name, kind, pos, size, color, visual=False, **extra):
    attr = dict(name=name, type=kind, pos=vec(pos), rgba=vec(color),
                group='1' if visual else '0', friction='1.1 .004 .0001', solref='.008 1')
    if size is not None: attr['size'] = vec(size)
    attr.update(dict(contype='0', conaffinity='0', mass='0') if visual else dict(density='650'))
    attr.update(extra)
    return E.SubElement(body, 'geom', **attr)

def shell(asset, body, name, z0, z1, r0, r1, color, thickness=.002, sides=N, visual=False, spout=False):
    # Independent convex wall wedges preserve an open cavity.
    for i in range(0 if visual else sides):
        points=[]
        for z, radius in ((z0,r0),(z1,r1)):
            for inner in (False, True):
                for j in (i,i+1):
                    a=2*math.pi*j/sides
                    extension=.013*max(0.,-math.cos(a))**18 if spout and z==z1 else 0.
                    rr=radius + extension - (thickness if inner else 0.)
                    points.append([rr*math.cos(a),rr*math.sin(a),z])
        key=name+str(i)
        E.SubElement(asset,'mesh',name=key,vertex=vec(np.ravel(points)))
        geom(body,key,'mesh',[0,0,0],None,(*color[:3],0.),mesh=key)
    # One continuous cosmetic shell avoids double-transparent radial wedge seams.
    vertices=[]
    for z,rad,inner in ((z0,r0,False),(z0,r0,True),(z1,r1,False),(z1,r1,True)):
        for i in range(sides):
            a=2*math.pi*i/sides
            extension=.013*max(0.,-math.cos(a))**18 if spout and z==z1 else 0.
            radius=rad+extension-(thickness if inner else 0.)
            vertices.append([radius*np.cos(a),radius*np.sin(a),z])
    faces=[]
    for i in range(sides):
        j=(i+1)%sides
        for quad in ((i,j,2*sides+j,2*sides+i),(sides+j,sides+i,3*sides+i,3*sides+j),
                     (j,i,sides+i,sides+j),(2*sides+i,2*sides+j,3*sides+j,3*sides+i)):
            faces.extend([(quad[0],quad[1],quad[2]),(quad[0],quad[2],quad[3])])
    key=name+'_surface'
    E.SubElement(asset,'mesh',name=key,vertex=vec(np.ravel(vertices)),face=' '.join(str(i) for i in np.ravel(faces)))
    geom(body,key,'mesh',[0,0,0],None,color,True,mesh=key)

def site(body,name,pos): E.SubElement(body,'site',name=name,pos=vec(pos),size='.0015',rgba='0 0 0 0')

def save(root,body,name,high,radius):
    for key,pos in [('bottom_site',[0,0,0]),('top_site',[0,0,high]),('horizontal_radius_site',[radius,0,0])]: site(body,key,pos)
    E.indent(root)
    E.ElementTree(root).write(ROOT/(name+'.xml'),encoding='unicode')

def cup():
    r,a,b=base('clear_boba_cup')
    geom(b,'base','cylinder',[0,0,FLOOR/2],[R0+.002,FLOOR/2],(.7,.85,.88,.35))
    shell(a,b,'wall',FLOOR,FLOOR+CUP_H,R0+.002,R1+.002,(.75,.9,.94,.20))
    shell(a,b,'rim',FLOOR+CUP_H-.001,FLOOR+CUP_H+.001,R1+.0025,R1+.0025,(.8,.9,.92,.65),thickness=.0025)
    for name,ml,color,half in [('pearls',10,(.25,.16,.12,.65),.0004),
                              ('milk',51,(.12,.48,.65,.95),.00055),
                              ('target75',112.5,(.86,.22,.07,1),.00095)]:
        h=height_for_ml(ml);radius=R0+(R1-R0)*h/CUP_H+.0023
        shell(a,b,'mark_'+name,FLOOR+h-half,FLOOR+h+half,radius,radius,color,thickness=.00035,visual=True)
    # Fine neutral quarter/half graduations distinct from the orange final target.
    for ml in (37.5,75):
        h=height_for_ml(ml)
        geom(b,'tick'+str(ml),'box',[-(R0+(R1-R0)*h/CUP_H+.0024),0,FLOOR+h],[.00035,.005,.00035],(.13,.22,.23,.9),True)
    # Printed-style vector strokes, following the taper on the robot-facing side.
    glyphs=[[(0,1),(1,1),(.2,0)],[(1,1),(0,1),(0,.55),(.9,.55),(1,.2),(.8,0),(0,0)],[(0,0),(1,1)]]
    mark=FLOOR+height_for_ml(112.5)
    for k,path in enumerate(glyphs):
        for j,(p0,p1) in enumerate(zip(path,path[1:])):
            endpoints=[]
            for u,v in (p0,p1):
                y=(k-1)*.004+u*.0028-.0014;z=mark+.003+v*.005
                radius=R0+(R1-R0)*(z-FLOOR)/CUP_H+.0024
                endpoints.extend([-np.sqrt(radius**2-y**2)-.0002,y,z])
            E.SubElement(b,'geom',name=f'label75_{k}_{j}',type='capsule',fromto=vec(endpoints),size='.00025',rgba='.60 .12 .035 1',group='1',contype='0',conaffinity='0',mass='0')
    for y,z in ((.0028,mark+.0075),(.0052,mark+.0035)):
        radius=R0+(R1-R0)*(z-FLOOR)/CUP_H+.0024
        geom(b,'percent_dot'+str(y),'sphere',[-np.sqrt(radius**2-y**2)-.0003,y,z],[.00048],(.60,.12,.035,1),True)
    # Non-contact fill slices are resized by the scene state; no hidden collider.
    for i in range(32):
        geom(b,'liquid'+str(i),'cylinder',[0,0,FLOOR],[.023,.0001],(.65,.38,.16,0),True)
    for i in range(60):
        geom(b,'pearl'+str(i),'sphere',[0,0,.008],[.0031],(.07,.027,.012,0),True)
    site(b,'grasp',[0,0,FLOOR+CUP_H-.006]);site(b,'mouth',[0,0,FLOOR+CUP_H])
    save(r,b,'cup',FLOOR+CUP_H+.001,.033)

def vessel(name,height,radius,color):
    r,a,b=base(name)
    geom(b,'base','cylinder',[0,0,.002],[radius,.002],(*color[:3],.85))
    shell(a,b,'body',.004,height-.024,radius,radius,color)
    shell(a,b,'lip_body',height-.024,height,radius,radius+.003,color,spout=True)
    shell(a,b,'rim',height-.002,height,radius+.003,radius+.003,(*color[:3],.85),spout=True)
    shell(a,b,'grip_band',.083,.106,radius+.001,radius+.001,(.25,.40,.43,1),thickness=.001,sides=12)
    for z in (.079,.109):shell(a,b,'grip_rib'+str(z),z,z+.004,radius+.004,radius+.004,(.25,.40,.43,1),thickness=.004,sides=12)
    for g in b.findall('geom'):
        if g.get('name','').startswith('grip_'):g.set('friction','2.0 .012 .0002');g.set('condim','4')
    # Handle is a real open loop opposite the spout, not an inaccessible solid block.
    handle=(.16,.31,.38,1) if name=='milk' else (.36,.22,.13,1)
    for label,pos,size in [('top',[radius+.015,0,.135],[.017,.006,.004]),
                            ('back',[radius+.030,0,.107],[.005,.008,.028]),
                            ('bottom',[radius+.015,0,.079],[.017,.006,.004])]:
        geom(b,'handle_'+label,'box',pos,size,handle,friction='2 .012 .0002',condim='4')
    for z in (.030,.055,.080):
        geom(b,'measure'+str(z),'box',[-radius-.0003,0,z],[.0004,.006,.0004],(.17,.18,.17,1),True)
    geom(b,'liquid','cylinder',[0,0,.03],[radius-.0022,.024],(.95,.92,.8,.97) if name=='milk' else (.50,.21,.035,.86),True)
    site(b,'grasp',[radius+.030,0,.116]);site(b,'mouth',[-radius-.016,0,height])
    save(r,b,name,height,radius+.034)

def topping_jar():
    r,a,b=base('pearl_jar')
    geom(b,'base','cylinder',[0,0,.002],[.026,.002],(.26,.20,.15,1))
    shell(a,b,'wall',.004,.126,.026,.026,(.93,.87,.72,.12),sides=12)
    shell(a,b,'flared_mouth',.126,.158,.026,.035,(.93,.87,.72,.16),sides=12,spout=True)
    shell(a,b,'rim',.156,.158,.035,.035,(.48,.31,.13,1),sides=12,thickness=.002,spout=True)
    shell(a,b,'grip_band',.083,.106,.027,.027,(.48,.32,.16,1),thickness=.001,sides=12)
    for z in (.079,.109):shell(a,b,'grip_rib'+str(z),z,z+.004,.030,.030,(.48,.32,.16,1),thickness=.004,sides=12)
    for g in b.findall('geom'):
        if g.get('name','').startswith('grip_'):g.set('friction','2.0 .012 .0002');g.set('condim','4')
    for label,pos,size in [('top',[.041,0,.135],[.017,.006,.004]),('back',[.056,0,.107],[.005,.008,.028]),('bottom',[.041,0,.079],[.017,.006,.004])]:
        geom(b,'handle_'+label,'box',pos,size,(.48,.32,.16,1),friction='2 .012 .0002',condim='4')
    for i in range(100): geom(b,'pearl'+str(i),'sphere',[0,0,.008],[.0034],(.09,.035,.017,1),True)
    site(b,'grasp',[.056,0,.116]);site(b,'mouth',[-.048,0,.158])
    save(r,b,'toppings',.158,.062)

def fixtures():
    r,a,b=base('cup_basket')
    cream=(.70,.59,.43,1)
    geom(b,'floor','box',[0,0,.002],[.047,.117,.002],cream)
    for s in (-1,1):
        geom(b,'side'+str(s),'box',[s*.046,0,.011],[.002,.117,.007],cream)
        geom(b,'end'+str(s),'box',[0,s*.116,.011],[.044,.002,.007],cream)
    # Low walls keep the complete cup grasp region clear.
    save(r,b,'basket',.018,.129)
    r,a,b=base('serving_coaster')
    geom(b,'base','cylinder',[0,0,.002],[.055,.002],(.24,.43,.40,1))
    shell(a,b,'edge',.0038,.0042,.052,.052,(.76,.83,.73,1),visual=True,thickness=.0008)
    save(r,b,'mat',.0042,.055)

def build():
    cup();vessel('milk',.142,.029,(.78,.9,.95,.30));vessel('tea',.164,.031,(.83,.7,.46,.26))
    topping_jar();fixtures()
    (ROOT/'dimensions.json').write_text(json.dumps(dict(cup_capacity_ml=150,
        cup_internal_bottom_radius_m=R0,cup_internal_top_radius_m=R1,cup_inner_height_m=CUP_H,
        cup_floor_top_m=FLOOR,cup_sides=N,marker_75_z_m=FLOOR+height_for_ml(112.5),
        marker_75_volume_ml=volume_ml(height_for_ml(112.5)),
        interpretation='marker includes topping equivalent occupied volume'),indent=2)+'\n')

if __name__=='__main__': build()
