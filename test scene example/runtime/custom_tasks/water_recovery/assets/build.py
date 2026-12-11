"""Open, contact-correct faceted mug and uncapped water bottle; metre units."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
ROOT=Path(__file__).resolve().parent

def v(x):return ' '.join(map(str,x))
def base(name):
 r=E.Element('mujoco',model=name);E.SubElement(r,'compiler',angle='radian');a=E.SubElement(r,'asset')
 b=E.SubElement(E.SubElement(E.SubElement(r,'worldbody'),'body'),'body',name='object');return r,a,b

def geom(b,name,kind,pos,size,color,**kw):
 attrs=dict(name=name,type=kind,pos=v(pos),rgba=v(color),group='0',density='450',friction='.8 .004 .0001',solref='.008 1')
 if size:attrs['size']=v(size)
 attrs.update(kw);E.SubElement(b,'geom',**attrs)

def ring(a,b,name,z0,z1,r0,r1,color,n=8,t=.003):
 for k in range(n):
  points=[]
  for z,ro in [(z0,r0),(z1,r1)]:
   for radius in [ro,ro-t]:
    for j in [k,k+1]:
     angle=2*np.pi*j/n+np.pi/n;points.append([radius*np.cos(angle),radius*np.sin(angle),z])
  key=name+str(k);E.SubElement(a,'mesh',name=key,vertex=v(np.array(points).ravel()))
  geom(b,key,'mesh',[0,0,0],None,color,mesh=key)

def save(r,b,name,h,radius):
 for name_site,pos in [('bottom_site',[0,0,0]),('top_site',[0,0,h]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=name_site,pos=v(pos),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')

def build():
 r,a,b=base('mug');cream=(.91,.87,.76,1);blue=(.10,.34,.48,1)
 geom(b,'base','cylinder',[0,0,.002],[.029,.002],cream)
 ring(a,b,'wall',.003,.070,.029,.035,cream)
 ring(a,b,'rim',.067,.072,.035,.035,blue)
 for name,pos,size in [('handle_top',[.044,0,.058],[.012,.006,.004]),('handle_outer',[.053,0,.038],[.004,.006,.020]),('handle_bottom',[.043,0,.018],[.012,.006,.004])]:geom(b,name,'box',pos,size,blue)
 geom(b,'liquid_surface','cylinder',[0,0,.005],[.027,.0006],(.12,.47,.91,0),contype='0',conaffinity='0',mass='0',group='1')
 E.SubElement(b,'site',name='grasp',pos='0 0 .04',size='.002',rgba='0 0 0 0')
 save(r,b,'cup',.072,.058)
 r,a,b=base('water_bottle');glass=(.25,.65,.78,.38)
 geom(b,'base','cylinder',[0,0,.002],[.032,.002],(.19,.49,.61,.65))
 ring(a,b,'body',.003,.12,.033,.033,glass)
 ring(a,b,'shoulder',.12,.143,.033,.022,glass)
 ring(a,b,'neck',.143,.169,.022,.022,glass)
 ring(a,b,'lip',.167,.173,.024,.024,(.16,.40,.50,1),t=.004)
 # Exterior grip stripes remain thin; cavity and neck are physically open.
 for z in [.040,.082]:ring(a,b,'stripe'+str(z),z,z+.002,.0335,.0335,(.13,.42,.53,1),t=.001)
 geom(b,'liquid_surface','cylinder',[0,0,.060],[.027,.0006],(.12,.47,.91,.85),contype='0',conaffinity='0',mass='0',group='1')
 E.SubElement(b,'site',name='grasp',pos='0 0 .10',size='.002',rgba='0 0 0 0')
 E.SubElement(b,'site',name='mouth',pos='0 0 .173',size='.002',rgba='0 0 0 0')
 save(r,b,'bottle',.173,.036)
 for name,half,col in [('mat',.080,(.22,.42,.39,1)),('spare_pad',.062,(.43,.49,.56,1))]:
  r,a,b=base(name);geom(b,'base','box',[0,0,.003],[half,half,.003],col)
  for axis in [0,1]:
   for sign in [-1,1]:
    pos=[0,0,.0062];pos[axis]=sign*(half-.008);size=[half-.008,half-.008,.0002];size[axis]=.001
    geom(b,'border'+str(axis)+str(sign),'box',pos,size,(.82,.87,.84,1),contype='0',conaffinity='0',mass='0',group='1')
  save(r,b,name,.006,half*1.42)
if __name__=='__main__':build()
