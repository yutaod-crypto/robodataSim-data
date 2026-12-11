"""Four-level opaque ingredient cabinet; SI units, rigid food approximations."""
from pathlib import Path
import xml.etree.ElementTree as E
from .food_shapes import build_food
ROOT=Path(__file__).resolve().parent
HEIGHTS=(.018,.018,.012,.014)
TIER_HEIGHT=.084
HANDLE_HEIGHT=.043
def vec(v):return ' '.join(map(str,v))
def geom(b,name,pos,size,color,visual=False,**kw):
 a=dict(name=name,type='box',pos=vec(pos),size=vec(size),rgba=vec(color),group='1' if visual else '0',friction='1.2 .006 .0001')
 a.update(dict(contype='0',conaffinity='0',mass='0') if visual else dict(density='250',solref='.008 1'));a.update(kw);E.SubElement(b,'geom',**a)
def base(name):
 r=E.Element('mujoco',model=name);E.SubElement(r,'compiler',angle='radian',autolimits='true');b=E.SubElement(E.SubElement(E.SubElement(r,'worldbody'),'body'),'body',name='object');return r,b

def save(r,b,name,high,radius):
 for n,p in [('bottom_site',[0,0,0]),('top_site',[0,0,high]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=n,pos=vec(p),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')
def build():
 shell=(.25,.31,.37,1);tray=(.56,.60,.62,1)
 for i in range(4):
  r,b=base('ingredient_drawer')
  # Underside channel for the spring ball and traveling cam: fixed-world roots must not trap it inside a solid floor.
  geom(b,'floor_back',[.065,0,.004],[.015,.073,.004],shell)
  for side in (-1,1):geom(b,'floor_side'+str(side),[-.015,side*.0405,.004],[.065,.0325,.004],shell)
  geom(b,'roof',[0,0,TIER_HEIGHT-.004],[.080,.073,.004],shell)
  geom(b,'back',[.077,0,.042],[.003,.073,.034],shell)
  for s in (-1,1):geom(b,'side'+str(s),[0,s*.070,.042],[.080,.003,.034],shell)
  d=E.SubElement(b,'body',name='drawer');E.SubElement(d,'joint',name='drawer_slide',type='slide',axis='-1 0 0',range='0 .190',damping='.35',frictionloss='.12',armature='.001')
  geom(d,'deck',[0,0,.012],[.072,.064,.004],tray)
  # Passive spring-ball detent, adapted from the purse task; active only near closure.
  plunger=E.SubElement(b,'body',name='detent_plunger',pos='.040 0 .0055')
  E.SubElement(plunger,'joint',name='detent_spring',type='slide',axis='0 0 1',range='-.0024 0',stiffness='2400',springref='0',damping='2.0',armature='.00001')
  geom(plunger,'detent_ball',[0,0,0],[.003],(.35,.37,.39,1),type='sphere',mass='.001',friction='.15 .001 .0001',solref='.004 1')
  geom(d,'detent_cam',[.045,0,.0113],[.0045],(.35,.37,.39,1),type='sphere',friction='.15 .001 .0001',solref='.004 1')

  geom(d,'front',[-.077,0,.042],[.003,.067,.033],shell)
  for s in (-1,1):geom(d,'handle_post'+str(s),[-.091,s*.027,HANDLE_HEIGHT],[.011,.004,.004],tray)
  geom(d,'handle',[-.102,0,HANDLE_HEIGHT],[.004,.031,.004],(.83,.73,.46,1),friction='2 .006 .001')
  E.SubElement(d,'site',name='drawer_grip',pos=vec([-.102,0,HANDLE_HEIGHT]),size='.002',rgba='0 0 0 0')
  for j in range(i+1):geom(d,'stripe'+str(j),[-.0803,(j-i/2)*.012,.060],[.0003,.003,.006],(.92,.92,.86,1),visual=True)
  save(r,b,'drawer_'+str(i),TIER_HEIGHT,.24)
 for i in range(4):
  r,b=base('ingredient');h=HEIGHTS[i]
  build_food(r,b,i,h)
  save(r,b,'part_'+str(i),h+.001,.045)
 r,b=base('cabinet');geom(b,'plinth',[0,0,.006],[.092,.085,.006],(.16,.20,.24,1));save(r,b,'cabinet',.012,.13)
 r,b=base('workmat');geom(b,'board',[0,0,.006],[.105,.105,.006],(.68,.49,.29,1));geom(b,'target',[0,0,.0122],[.041,.041,.0002],(.84,.70,.48,1),visual=True);save(r,b,'workmat',.013,.15)
if __name__=='__main__':build()
