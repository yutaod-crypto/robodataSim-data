"""Rigid clutch-purse approximation with passive wall-free sliding inserts; metres/radians."""
from pathlib import Path
import xml.etree.ElementTree as E
try:
 from .scale import SCALE
except ImportError:
 from scale import SCALE
ROOT=Path(__file__).resolve().parent
COLORS=[(.12,.48,.46,1),(.63,.29,.16,1),(.24,.30,.61,1)]
def vec(x):return ' '.join(map(str,x))
def geom(b,name,pos,size,color,kind='box',visual=False,**kw):
 attrs=dict(name=name,type=kind,pos=vec(pos),size=vec(size),rgba=vec(color),group='1' if visual else '0',friction='.9 .004 .0001')
 attrs.update(dict(contype='0',conaffinity='0',mass='0') if visual else dict(density='180',solref='.006 1'))
 attrs.update(kw);return E.SubElement(b,'geom',**attrs)
def base(name):
 r=E.Element('mujoco',model=name);E.SubElement(r,'compiler',angle='radian',autolimits='true');b=E.SubElement(E.SubElement(E.SubElement(r,'worldbody'),'body'),'body',name='object');return r,b
def save(r,b,name,high,radius):
 for n,p in [('bottom_site',[0,0,0]),('top_site',[0,0,high]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=n,pos=vec(p),size='.001',rgba='0 0 0 0')
 # Scale geometry, placement sites, slider travel and explicit masses together.
 for node in b.iter():
  for attr in ('pos','size'):
   if attr in node.attrib:node.set(attr,vec([float(v)*SCALE for v in node.get(attr).split()]))
  if node.tag=='joint' and node.get('type')=='slide':
   node.set('range',vec([float(v)*SCALE for v in node.get('range').split()]))
  if 'mass' in node.attrib:node.set('mass',str(float(node.get('mass'))*SCALE**3))
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')
def build():
 for i,color in enumerate(COLORS):
  r,b=base('purse');geom(b,'floor',[0,0,.004],[.070,.055,.004],color,friction='2 .01 .001',condim='4')
  # Fixed shell: opening on local -X, the existing robot-facing front.
  for side in (-1,1):
   geom(b,f'wall_{side}',[0,side*.053,.042],[.070,.004,.030],color)
  geom(b,'back',[.068,0,.042],[.004,.049,.030],color)
  geom(b,'roof',[0,0,.075],[.072,.057,.003],color)
  # Original gold lid handle, now rigidly mounted on the fixed top.
  for x in (-.023,.023):
   geom(b,'top_handle_leg'+str(x),[x,0,.085],[.005,.006,.010],(.78,.70,.51,1))
  geom(b,'top_handle_bar',[0,0,.095],[.028,.006,.004],(.78,.70,.51,1),friction='2 .006 .001',condim='4')
  E.SubElement(b,'site',name='carry_grip',pos='0 0 .095',size='.002',rgba='0 0 0 0')
  drawer=E.SubElement(b,'body',name='drawer',pos='0 0 0')
  E.SubElement(drawer,'joint',name='drawer_slide',type='slide',axis='-1 0 0',range='0 .125',damping='.25',frictionloss='.035',armature='.001')
  geom(drawer,'deck',[0,0,.012],[.062,.048,.003],color,friction='2 .01 .001',condim='4')
  # Passive ball detent under the deck, independent of the drawer joint.
  # The sprung ball crosses a small cam only near closure; no full-travel brake.
  plunger=E.SubElement(b,'body',name='detent_plunger',pos='.040 0 .004')
  E.SubElement(plunger,'joint',name='detent_spring',type='slide',axis='0 0 1',range='-.005 0',stiffness='600',springref='0',damping='.08',armature='.00001')
  geom(plunger,'detent_ball',[0,0,0],[.003],(.35,.37,.39,1),kind='sphere',mass='.001',friction='.15 .001 .0001',solref='.004 1')
  geom(drawer,'detent_cam',[.045,0,.010],[.0055],(.35,.37,.39,1),kind='sphere',friction='.15 .001 .0001',solref='.004 1')

  geom(drawer,'fascia',[-.068,0,.039],[.003,.049,.030],color)
  # Repurpose the existing dark front carry handle, with its original geometry.
  geom(drawer,'carry_mount',[-.077,0,.063],[.009,.018,.028],color)
  for side in (-1,1):
   geom(drawer,'carry_stem'+str(side),[-.090,side*.023,.091],[.021,.005,.006],color)
   geom(drawer,'carry_post'+str(side),[-.105,side*.023,.103],[.005,.005,.012],color)
  geom(drawer,'carry_tab',[-.105,0,.116],[.010,.028,.006],(.20,.21,.22,1),friction='2 .006 .001',condim='4')
  E.SubElement(drawer,'site',name='drawer_grip',pos='-.105 0 .116',size='.002',rgba='0 0 0 0')
  for j in range(i+1):
   x=(j-i/2)*.013
   geom(b,'badge_'+str(j),[x,.018,.0784],[.003,.011,.0004],(.93,.88,.73,1),visual=True)
   geom(drawer,'front_badge_'+str(j),[-.0714,x,.029],[.0004,.003,.010],(.93,.88,.73,1),visual=True)
  save(r,b,'purse_'+str(i),.13,.21)
 r,b=base('token');geom(b,'fob',[0,0,.011],[.016,.012,.011],(.88,.69,.20,1),mass='.005',friction='1.5 .006 .001')
 geom(b,'mark',[0,0,.0223],[.009,.002,.0003],(.12,.12,.12,1),visual=True);save(r,b,'token',.023,.021)
 r,b=base('cabinet');wood=(.68,.58,.43,1)
 geom(b,'base',[0,0,.006],[.12,.35,.006],wood)
 geom(b,'back',[.116,0,.026],[.004,.35,.014],wood)
 for i,y in enumerate((-.35,-.115,.115,.35)):geom(b,'divider_'+str(i),[0,y,.026],[.12,.004,.014],wood)
 for i,y in enumerate((-.23,0,.23)):geom(b,'slot_'+str(i),[-.01,y,.0123],[.09,.09,.0003],(.38,.35,.29,1),visual=True)
 save(r,b,'cabinet',.040,.37)
 r,b=base('tray');geom(b,'base',[0,0,.003],[.055,.05,.003],(.74,.77,.80,1))
 for s in (-1,1):geom(b,'edge_x'+str(s),[s*.052,0,.009],[.003,.05,.006],(.40,.43,.46,1));geom(b,'edge_y'+str(s),[0,s*.047,.009],[.05,.003,.006],(.40,.43,.46,1))
 save(r,b,'tray',.015,.08)
if __name__=='__main__':build()
