"""Two differently shaped movable protective cases, fragile contents, shipping box."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
from custom_tasks.water_recovery.assets.build import base,geom,v,ring
ROOT=Path(__file__).resolve().parent
BOTTLE=(.13,.43,.30,1);JAR=(.69,.35,.15,1)
def save(r,b,n,h,radius=.1):
 for key,pos in [('bottom_site',[0,0,0]),('top_site',[0,0,h]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=key,pos=v(pos),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(n+'.xml'),encoding='unicode')
def box(b,prefix,hx,hy,height,color):
 geom(b,prefix+'_floor','box',[0,0,.003],[hx,hy,.003],color)
 for side in [-1,1]:
  geom(b,prefix+'_x'+str(side),'box',[side*hx,0,height/2],[.003,hy,height/2],color)
  geom(b,prefix+'_y'+str(side),'box',[0,side*hy,height/2],[hx,.003,height/2],color)
def disc(a,b,name,radius,z0,z1,color,center=(0,0),**kw):
 points=[[center[0]+radius*np.cos(t),center[1]+radius*np.sin(t),z] for z in [z0,z1] for t in np.arange(8)*np.pi/4+np.pi/8]
 E.SubElement(a,'mesh',name=name,vertex=v(np.array(points).ravel()));geom(b,name,'mesh',[0,0,0],None,color,mesh=name,**kw)
def hinge(b,name,pos,friction):
 lid=E.SubElement(b,'body',name=name+'_lid',pos=v(pos));E.SubElement(lid,'joint',name=name+'_hinge',type='hinge',axis='0 1 0',range='0 2.45',damping='.018',frictionloss=str(friction),armature='.00006');return lid

def build():
 tan=(.62,.43,.26,1)
 r,a,b=base('shipping_box');box(b,'outer',.110,.112,.073,tan)
 lid=hinge(b,'outer',[.113,0,.077],.10)
 geom(lid,'outer_panel','box',[-.113,0,0],[.113,.116,.004],tan,mass='.055')
 # T-shaped side grip: finger approach stays outside the broad panel.
 geom(lid,'outer_handle_stem','box',[-.110,-.144,0],[.006,.030,.004],(.22,.31,.36,1),mass='.002')
 geom(lid,'outer_handle','box',[-.110,-.175,0],[.023,.007,.008],(.88,.88,.80,1),mass='.003')
 save(r,b,'box',.26,.15)
 r,a,b=base('bottle_case');box(b,'case',.080,.033,.050,(.20,.28,.26,1))
 lid=hinge(b,'inner',[.080,0,.054],.025);geom(lid,'inner_panel','box',[-.080,0,0],[.080,.033,.0025],BOTTLE,mass='.025')
 geom(lid,'inner_handle','box',[-.169,0,0],[.014,.012,.006],(.90,.89,.79,1),mass='.002')
 save(r,b,'bottle_case',.20,.085)
 r,a,b=base('jar_case');disc(a,b,'base',.060,0,.006,(.29,.24,.21,1),mass='.180');ring(a,b,'wall',.006,.050,.044,.037,(.29,.24,.21,1),n=8,t=.004);disc(a,b,'liner',.039,.006,.010,(.85,.74,.56,1))
 lid=hinge(b,'inner',[.041,0,.054],.020);disc(a,lid,'inner_panel',.037,-.0025,.0025,JAR,center=(-.041,0),mass='.020');geom(lid,'inner_handle','box',[-.066,0,.007],[.009,.012,.004],(.90,.89,.79,1),mass='.002')
 save(r,b,'jar_case',.15,.061)
 # Compressible foam approximation: graspable backing and spring-supported cells.
 r,a,b=base('foam_pad');geom(b,'backing','box',[0,0,.001],[.065,.026,.001],(.035,.16,.37,1),mass='.012')
 for ix in range(5):
  for iy in range(3):
   cell=E.SubElement(b,'body',name=f'cell_{ix}_{iy}',pos=v([-.052+ix*.026,-.017+iy*.017,.0045]))
   E.SubElement(cell,'joint',name=f'compression_{ix}_{iy}',type='slide',axis='0 0 1',range='-.0025 0',stiffness='80',springref='0',damping='.5',armature='.00001')
   geom(cell,f'surface_{ix}_{iy}','box',[0,0,0],[.0128,.0083,.0025],(.04,.42,.86,1),mass='.0008')
 for side in [-1,1]:geom(b,'grip_tab'+str(side),'box',[side*.061,0,.007],[.004,.011,.005],(.08,.24,.55,1),mass='.002')
 save(r,b,'foam_pad',.012,.07)
 # Faceted bottle starts lying on a flat facet, preventing unbounded rolling.
 r,a,b=base('bottle')
 for name,x0,x1,rad0,rad1,color in [('body',-.055,.025,.018,.018,BOTTLE),('shoulder',.025,.040,.018,.009,BOTTLE),('neck',.040,.060,.009,.009,BOTTLE),('cork',.060,.065,.009,.009,(.72,.57,.33,1))]:
  points=[[x,rad*np.cos(t),.018*np.cos(np.pi/8)+rad*np.sin(t)] for x,rad in [(x0,rad0),(x1,rad1)] for t in np.arange(8)*np.pi/4+np.pi/8]
  E.SubElement(a,'mesh',name=name,vertex=v(np.array(points).ravel()));geom(b,name,'mesh',[0,0,0],None,color,mesh=name,density='750')
 geom(b,'label','box',[-.016,0,.034],[.021,.010,.001],(.93,.89,.74,1),contype='0',conaffinity='0',mass='0',group='1');save(r,b,'bottle',.038,.066)
 r,a,b=base('jar');disc(a,b,'glass',.025,0,.034,JAR,density='850');disc(a,b,'cap',.026,.034,.040,(.80,.81,.80,1));geom(b,'label','box',[-.0233,0,.018],[.0005,.013,.009],(.94,.91,.79,1),contype='0',conaffinity='0',mass='0',group='1');save(r,b,'jar',.040,.03)
if __name__=='__main__':build()
