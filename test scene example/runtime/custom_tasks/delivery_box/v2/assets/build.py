"""Recognizable primitive food-packaging assets; centimetre-scale packing clearance."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
HERE=Path(__file__).resolve().parent
SPECS={'cup':(.076,.076,.115),'jar':(.070,.070,.064),'bottle':(.0566,.0566,.185),'spoon':(.160,.034,.022)}

def vec(x):return ' '.join(map(str,x))
def geom(body,name,kind,pos,size,rgba,density=450,**kw):
    return ET.SubElement(body,'geom',name=name,type=kind,pos=vec(pos),size=vec(size),rgba=vec(rgba),
                         group='0',density=str(density),friction='1 .008 .0002',solref='.008 1',**kw)
def root(name):
    r=ET.Element('mujoco',model=name);ET.SubElement(r,'compiler',angle='radian',autolimits='true')
    b=ET.SubElement(ET.SubElement(ET.SubElement(r,'worldbody'),'body'),'body',name='object')
    return r,b

def save(r,b,name,height,radius):
    for key,p in [('bottom_site',[0,0,0 if name=='box' else -height/2]),('top_site',[0,0,.36 if name=='box' else height/2]),('horizontal_radius_site',[radius,0,0])]:
        ET.SubElement(b,'site',name=key,pos=vec(p),size='.001',rgba='0 0 0 0')
    ET.indent(r);ET.ElementTree(r).write(HERE/(name+'.xml'),encoding='unicode')

def facet(root,body,name,levels,rgba,density):
    """Convex eight-sided solid. Visual and collision use the same mesh."""
    asset=root.find('asset')
    if asset is None:asset=ET.SubElement(root,'asset')
    vertices=[]
    for z,radius in levels:
        for i in range(8):
            angle=math.pi/8+i*math.pi/4
            vertices.extend([radius*math.cos(angle),radius*math.sin(angle),z])
    ET.SubElement(asset,'mesh',name=name+'_mesh',vertex=vec(vertices))
    ET.SubElement(body,'geom',name=name,type='mesh',mesh=name+'_mesh',rgba=vec(rgba),
                  group='0',density=str(density),friction='1 .008 .0002',solref='.008 1')

def build():
    tan=(.68,.45,.24,1);white=(.94,.93,.88,1);silver=(.65,.69,.72,1)
    r,b=root('cup')
    facet(r,b,'paper',[(-.0575,.026),(.0485,.035)],tan,220)
    facet(r,b,'lid_rim',[(.0465,.038),(.0525,.038)],white,200)
    facet(r,b,'lid_top',[(.0525,.036),(.0575,.036)],white,200)
    facet(r,b,'sleeve',[(-.022,.0315),(.014,.0345)],(.37,.22,.11,1),180)
    save(r,b,'cup',.115,.038)
    r,b=root('jar')
    facet(r,b,'glass',[(-.032,.033),(.025,.033)],(.43,.53,.32,1),400)
    facet(r,b,'label',[(-.021,.0334),(.016,.0334)],(.92,.85,.64,1),50)
    facet(r,b,'lid',[(.025,.035),(.032,.035)],silver,400)
    save(r,b,'jar',.064,.035)
    r,b=root('bottle')
    facet(r,b,'body',[(-.0925,.025),(-.085,.028),(.040,.028),(.058,.011)],(.31,.65,.79,1),180)
    facet(r,b,'neck',[(.058,.011),(.0815,.011)],(.31,.65,.79,1),180)
    facet(r,b,'cap',[(.0815,.013),(.0925,.013)],(.08,.27,.53,1),250)
    facet(r,b,'label',[(-.049,.0283),(.003,.0283)],(.88,.94,.96,1),50)
    save(r,b,'bottle',.185,.0283)
    r,b=root('spoon')
    # Bent handle leaves a real pinch region above the table while bowl and tail rest on it.
    for name,a,c,radius in [('tail',[-.074,0,0],[-.040,0,.010],.005),
                           ('grip',[-.040,0,.010],[.006,0,.010],.006),
                           ('neck',[.006,0,.010],[.028,0,.004],.004)]:
        g=geom(b,name,'capsule',[0,0,0],[radius],silver,2500,fromto=vec(a+c));g.attrib.pop('pos')
    geom(b,'bowl','ellipsoid',[.052,0,0],[.028,.017,.006],silver,2500)
    save(r,b,'spoon',.022,.080)
    r,b=root('box')
    brown=(.53,.32,.17,1);liner=(.69,.47,.26,1)
    geom(b,'floor','box',[0,0,.003],[.131,.1085,.003],liner,250)
    for x in [-.128,.128]:geom(b,'end_'+str(x),'box',[x,0,.0455],[.003,.1085,.0395],brown,250)
    for y in [-.1055,.1055]:geom(b,'side_'+str(y),'box',[0,y,.0455],[.125,.003,.0395],brown,250)
    lid=ET.SubElement(b,'body',name='lid',pos='.134 0 .091')
    ET.SubElement(lid,'joint',name='lid_hinge',axis='0 1 0',range='0 2.443460953',damping='.08',frictionloss='.01',armature='.001')
    geom(lid,'panel','box',[-.134,0,0],[.134,.1115,.003],liner,250)
    for sign,name in [(1,'left'),(-1,'right')]:
        geom(lid,'push_tab_'+name,'box',[-.085,sign*.145,0],[.045,.04,.003],liner,250)
    geom(lid,'flap','box',[-.271,0,-.012],[.002,.1085,.015],brown,250)
    save(r,b,'box',.5,.18)
    print(HERE)

if __name__=='__main__':build()
