"""Deterministic compound food visuals with simple convex contact meshes.

Dimensions remain within the task's original bounds. Rigid toy-food thicknesses
are retained for grasping; surface detail has no mass or collision.
"""
import math
import random
import xml.etree.ElementTree as E

def vec(v):return ' '.join(f'{x:.7g}' for x in v)

def mesh(root, name, outline, bottom, top):
    """Closed prism; bottom/top may be per-vertex heights."""
    n=len(outline)
    lo=[bottom]*n if isinstance(bottom,(int,float)) else bottom
    hi=[top]*n if isinstance(top,(int,float)) else top
    vertices=[(x,y,z) for heights in (lo,hi) for (x,y),z in zip(outline,heights)]
    vertices.extend([(0,0,min(lo)),(0,0,max(hi))])
    faces=[]
    for j in range(n):
        k=(j+1)%n
        faces.extend([(2*n,k,j),(2*n+1,n+j,n+k),(j,k,n+k),(j,n+k,n+j)])
    asset=root.find('asset')
    if asset is None:asset=E.SubElement(root,'asset')
    E.SubElement(asset,'mesh',name=name,vertex=vec([x for v in vertices for x in v]),face=' '.join(str(x) for f in faces for x in f))

def shape(body,name,mesh_name,color,mass=None):
    a=dict(name=name,type='mesh',mesh=mesh_name,rgba=vec(color),group='0' if mass else '1',friction='1.2 .006 .0001',solref='.008 1')
    if mass:a['mass']=str(mass)
    else:a.update(contype='0',conaffinity='0',mass='0')
    E.SubElement(body,'geom',**a)

def detail(body,name,pos,size,color,kind='ellipsoid',**kw):
    E.SubElement(body,'geom',name=name,type=kind,pos=vec(pos),size=vec(size),rgba=vec(color),group='1',contype='0',conaffinity='0',mass='0',**kw)

def vein(body,name,p1,p2,radius,color):
    E.SubElement(body,'geom',name=name,type='capsule',fromto=vec([*p1,*p2]),size=str(radius),rgba=vec(color),group='1',contype='0',conaffinity='0',mass='0')

def rounded_outline(wx,wy,radius,n=8):
    out=[]
    for cx,cy,start in ((wx-radius,wy-radius,0),(-wx+radius,wy-radius,90),(-wx+radius,-wy+radius,180),(wx-radius,-wy+radius,270)):
        for j in range(n+1):
            a=math.radians(start+j*90/n);out.append((cx+radius*math.cos(a),cy+radius*math.sin(a)))
    return out

def build_food(root,body,i,h):
    rng=random.Random(712 if i<2 else 712+i)
    if i<2:
        # Loaf slice with a broad domed crown, soft bottom corners, straight pinch sides.
        outline=rounded_outline(.031,.031,.008)
        outline=[(x*(.90 if y<-.022 else 1),y) for x,y in outline]
        mesh(root,'bread_crust',outline,0,h);shape(body,'crust','bread_crust',(.56,.27,.075,1),.032)
        inner=[(x*.89,y*.89) for x,y in outline]
        mesh(root,'bread_crumb',inner,.00015,h+.00015);shape(body,'crumb','bread_crumb',(.96,.84,.61,1))
        # Irregular flattened pores on both cut faces, deterministic and identical on breads.
        for j in range(88):
            x=rng.uniform(-.024,.024);y=rng.uniform(-.024,.024)
            if abs(x)>.021 and abs(y)>.021:continue
            size=(rng.uniform(.0004,.0014),rng.uniform(.0003,.001),.00008)
            col=rng.choice(((.79,.63,.39,1),(.86,.72,.48,1),(.91,.78,.54,1)))
            for side,z in (('top',h+.00019),('bottom',.00010)):
                detail(body,f'pore_{side}_{j}',[x,y,z],size,col)
        # Small crust freckles make the edge read as baked bread, without protrusions.
        for j in range(32):
            x,y=outline[j%len(outline)];detail(body,f'crust_fleck{j}',[x*.995,y*.995,rng.uniform(.002,h-.002)],[.0007,.0007,.0004],(.43,.19,.055,1))
    elif i==2:
        outline=[];tops=[];bottoms=[]
        for j in range(80):
            a=2*math.pi*j/80;r=.027*(1+.055*math.sin(9*a)+.018*math.sin(17*a))
            outline.append((r*math.cos(a),r*math.sin(a)))
            tops.append(h-.0015+.0015*math.sin(9*a));bottoms.append(.002+.0015*math.sin(9*a))
        mesh(root,'lettuce_leaf',outline,bottoms,tops);shape(body,'leaf','lettuce_leaf',(.23,.53,.075,1),.016)
        # A broad central leaf surface and rippled perimeter, stable central support.
        inner=[(x*.78,y*.78) for x,y in outline]
        mesh(root,'lettuce_inner',inner,.0001,h-.0001);shape(body,'leaf_inner','lettuce_inner',(.32,.64,.11,1))
        # Contact support matches the visible central thickness; both meshes share mass budget.
        g=body.find("geom[@name='leaf_inner']");g.set('contype','1');g.set('conaffinity','1');g.set('group','0');g.set('mass','.002')
        body.find("geom[@name='leaf']").set('mass','.014')
        vein(body,'midrib',(0,-.024,h),(0,.024,h),.00055,(.63,.78,.28,1))
        for j in range(5):
            y=-.017+j*.007
            for sign in (-1,1):
                x=sign*(.019-abs(y)*.24)
                vein(body,f'vein{j}_{sign}',(0,y,h),(x,y+.005,h-.0003),.00027,(.54,.74,.22,1))
                vein(body,f'branch{j}_{sign}',(x*.5,y+.0025,h),(x*.8,y+.008,h-.0004),.00015,(.48,.69,.18,1))
    else:
        outline=rounded_outline(.029,.029,.013,12)
        outline=[(x*(1-.012*math.sin(j*1.7)),y*(1-.012*math.cos(j*1.4))) for j,(x,y) in enumerate(outline)]
        mesh(root,'meat_edge',outline,0,h);shape(body,'meat','meat_edge',(.53,.115,.105,1),.026)
        inner=[(x*.965,y*.965) for x,y in outline]
        mesh(root,'meat_face',inner,.0001,h+.0001);shape(body,'cut_face','meat_face',(.72,.25,.24,1))
        for j in range(95):
            x=rng.uniform(-.025,.025);y=rng.uniform(-.025,.025)
            if abs(x)>.020 and abs(y)>.020:continue
            col=rng.choice(((.91,.66,.53,1),(.85,.49,.40,1),(.58,.16,.14,1)))
            detail(body,f'marbling{j}',[x,y,h+.00018],[rng.uniform(.00035,.0014),rng.uniform(.0003,.0009),.00008],col)
