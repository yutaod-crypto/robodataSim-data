"""Original simplified keyed connector assembly; dimensions in metres."""
from pathlib import Path
import xml.etree.ElementTree as E
from custom_tasks.water_recovery.assets.build import base,geom,v
ROOT=Path(__file__).resolve().parent
BLUE=(.06,.30,.64,1);GREY=(.39,.45,.50,1);DARK=(.12,.16,.20,1);METAL=(.67,.72,.76,1)
def save(r,b,name,h,radius):
 for n,p in [('bottom_site',[0,0,0]),('top_site',[0,0,h]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=n,pos=v(p),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')
def build():
 r,a,b=base('housing')
 geom(b,'base','box',[0,0,.004],[.094,.074,.004],GREY)
 for x in [-1,1]:geom(b,'wall_x'+str(x),'box',[x*.091,0,.041],[.003,.074,.033],GREY)
 for y in [-1,1]:geom(b,'wall_y'+str(y),'box',[0,y*.071,.041],[.088,.003,.033],GREY)
 # Two separate module bays with open central channels.
 for c in [-.037,.037]:
  for y in [-1,1]:geom(b,'bay_y'+str(c)+str(y),'box',[c,y*.028,.018],[.029,.003,.010],DARK)
  for x in [-1,1]:geom(b,'bay_x'+str(c)+str(x),'box',[c+x*.029,0,.018],[.002,.025,.010],DARK)
 # Mounting ears and visible captive screw heads.
 for x in [-1,1]:
  for y in [-1,1]:
   geom(b,'foot'+str(x)+str(y),'box',[x*.089,y*.079,.003],[.010,.009,.003],GREY)
   geom(b,'screw'+str(x)+str(y),'cylinder',[x*.089,y*.080,.007],[.003,.001],METAL)
 lid=E.SubElement(b,'body',name='lid',pos='0 .074 .078')
 E.SubElement(lid,'joint',name='lid_hinge',type='hinge',axis='1 0 0',range='-2.53 0',damping='.04',frictionloss='.22',armature='.002')
 geom(lid,'lid_panel','box',[0,-.074,0],[.094,.074,.003],GREY)
 geom(lid,'lid_inset','box',[0,-.074,.0035],[.076,.055,.0005],(.27,.33,.39,1),contype='0',conaffinity='0',mass='0',group='1')
 geom(lid,'lid_tab','box',[0,-.153,.003],[.024,.012,.007],BLUE)
 for x in [-.07,0,.07]:geom(b,'hinge_barrel'+str(x),'cylinder',[x,.074,.078],[.005,.019],METAL,euler='0 1.57079632679 0',contype='0',conaffinity='0',mass='0',group='1')
 save(r,b,'housing',.085,.14)
 # Two graspable modules. Upper walls form an actual receiving well.
 for name,color in [('left_module',(.12,.48,.48,1)),('right_module',(.58,.63,.70,1))]:
  r,a,b=base(name)
  geom(b,'base','box',[0,0,.009],[.026,.024,.009],color)
  for x in [-1,1]:geom(b,'well_x'+str(x),'box',[x*.0175,0,.028],[.0085,.024,.010],color)
  for y in [-1,1]:geom(b,'well_y'+str(y),'box',[0,y*.0165,.028],[.009,.0075,.010],color)
  # Recessed decorative contacts are separate from the fit-critical well walls.
  for x in [-.015,.015]:
   for y in [-.014,0,.014]:geom(b,'contact'+str(x)+str(y),'cylinder',[x,y,.0385],[.002,.0005],METAL,contype='0',conaffinity='0',mass='0',group='1')
  for y in [-1,1]:geom(b,'grip'+str(y),'box',[0,y*.022,.012],[.016,.002,.007],DARK,contype='0',conaffinity='0',mass='0',group='1')
  save(r,b,name,.039,.037)
 for name,damaged in [('bridge',False),('damaged_bridge',True)]:
  r,a,b=base(name)
  geom(b,'crossbar','box',[0,0,.022],[.052,.013,.004],BLUE)
  geom(b,'grasp_ridge','box',[0,0,.032],[.021,.009,.006],BLUE)
  for x in [-.037,.037]:
   bad=damaged and x>0
   geom(b,'plug'+str(x),'box',[x,.012 if bad else 0,.009],[.006,.006,.009],BLUE,euler='.5 0 0' if bad else '0 0 0')
   geom(b,'shoulder'+str(x),'box',[x,0,.020],[.011,.015,.002],(.04,.21,.46,1))
   for y in [-1,1]:geom(b,'contact'+str(x)+str(y),'box',[x,y*.0063,.010],[.003,.0003,.005],METAL,contype='0',conaffinity='0',mass='0',group='1')
  for x in [-.014,-.007,0,.007,.014]:geom(b,'rib'+str(x),'box',[x,-.010,.032],[.001,.001,.005],DARK,contype='0',conaffinity='0',mass='0',group='1')
  save(r,b,name,.038,.055)
 for name,color in [('spare_cradle',(.20,.38,.32,1)),('discard_tray',(.48,.30,.22,1))]:
  r,a,b=base(name);geom(b,'floor','box',[0,0,.003],[.062,.045,.003],color)
  for x in [-1,1]:geom(b,'edge_x'+str(x),'box',[x*.060,0,.009],[.002,.045,.003],color)
  for y in [-1,1]:geom(b,'edge_y'+str(y),'box',[0,y*.043,.009],[.058,.002,.003],color)
  save(r,b,name,.012,.069)
if __name__=='__main__':build()
