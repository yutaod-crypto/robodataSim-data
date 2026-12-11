"""Recognizable hollow tableware and low, patterned setting mats."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
from custom_tasks.water_recovery.assets.build import base,geom,ring,v
ROOT=Path(__file__).resolve().parent
HEIGHT={'cup':.072,'glass':.090,'bowl':.032,'plate':.012,'serving':.042}
def save(r,b,name,h,radius):
 for key,pos in [('bottom_site',[0,0,0]),('top_site',[0,0,h]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=key,pos=v(pos),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')
def main():
 for kind in HEIGHT:
  r,a,b=base(kind);h=HEIGHT[kind]
  col={'cup':(.06,.30,.78,1),'glass':(.55,.83,.90,.32),'bowl':(.91,.34,.07,1),'plate':(.94,.94,.91,1),'serving':(.08,.45,.39,1)}[kind]
  if kind=='plate':
   geom(b,'base','cylinder',[0,0,.0025],[.039,.0025],col)
   ring(a,b,'sloped_rim',.003,.010,.039,.055,col,n=24,t=.004)
   ring(a,b,'rolled_edge',.009,.014,.055,.055,col,n=24,t=.006)
   for g in b.findall('geom'):g.attrib.update(condim='6',friction='1.2 .008 .003')
   save(r,b,kind,.014,.056);continue
  r0=.021 if kind=='glass' else .022 if kind=='bowl' else .027;r1=.025 if kind=='glass' else .034
  geom(b,'base','cylinder',[0,0,.002],[r0,.002],col)
  ring(a,b,'wall',.003,h,r0,r1,col,n=12)
  rim=(.68,.86,.91,.8) if kind=='glass' else col
  ring(a,b,'rim',h-.003,h,r1,r1,rim,n=12)
  if kind=='cup':
   for key,pos,size in [('upper',[.043,0,.058],[.012,.005,.004]),('outer',[.052,0,.038],[.004,.005,.020]),('lower',[.043,0,.018],[.012,.005,.004])]:geom(b,key,'box',pos,size,col)
  save(r,b,kind,h,.058 if kind=='cup' else .036)
 for kind,col in [('spoon',(.65,.70,.76,1)),('fork',(.52,.29,.12,1))]:
  r,a,b=base(kind)
  # Thick, graspable handles; long axis local Y and finger closure local X.
  geom(b,'handle','box',[0,-.021,.006],[.007,.028,.006],col)
  if kind=='spoon':
   geom(b,'scoop','ellipsoid',[0,.024,.005],[.016,.021,.004],col)
   geom(b,'scoop_inner','ellipsoid',[0,.025,.008],[.012,.016,.001],(.34,.39,.46,1),contype='0',conaffinity='0',group='1',mass='0')
  else:
   geom(b,'head','box',[0,.010,.005],[.014,.009,.005],col)
   for i,x in enumerate([-.011,-.004,.004,.011]):geom(b,'tine'+str(i),'box',[x,.032,.005],[.002,.016,.005],col)
  save(r,b,kind,.012,.052)
 for kind in ['woven_mat','coaster','napkin','finish']:
  r,a,b=base(kind)
  if kind in ['woven_mat','coaster','finish']:
   radius={'woven_mat':.088,'coaster':.072,'finish':.052}[kind]
   col=(.61,.43,.25,1) if kind!='coaster' else (.72,.57,.38,1)
   geom(b,'base','cylinder',[0,0,.003],[radius,.003],col)
   # Thin concentric braid lines and crossed strands suggest woven rattan.
   for i,rr in enumerate(np.arange(radius-.001,.003,-.002)):
    shade=(.70,.54,.34,1) if i%2 else (.60,.43,.25,1)
    geom(b,'weave'+str(i),'cylinder',[0,0,.0061+i*.000004],[rr,.00003],shade,contype='0',conaffinity='0',group='1',mass='0')
   if kind!='finish':
    ring(a,b,'placement_stitch',.0064,.0067,.065,.065,(.28,.20,.13,1),n=32,t=.0015)
    for g in b.findall('geom'):
     if g.get('name','').startswith('placement_stitch'):g.attrib.update(contype='0',conaffinity='0',group='1',mass='0')
  else:
   geom(b,'folded_linen','box',[0,0,.003],[.050,.071,.003],(.87,.84,.76,1))
   for i,x in enumerate(np.linspace(-.047,.047,28)):
    geom(b,'thread'+str(i),'box',[x,0,.0062],[.00018,.068,.00012],(.76,.72,.63,1),contype='0',conaffinity='0',group='1',mass='0')
   for axis,extent in [(0,.032),(1,.060)]:
    for sign in [-1,1]:
     pos=[0,0,.0065];pos[axis]=sign*extent;size=[.032,.060,.00025];size[axis]=.0007
     geom(b,'stitched_bound'+str(axis)+str(sign),'box',pos,size,(.40,.37,.31,1),contype='0',conaffinity='0',group='1',mass='0')
  save(r,b,kind,.006,.09)
 # Decorative tabletop and runner are visual-only; the original TableArena
 # supplies all table contact. Background plant is outside the manipulation area.
 r,a,b=base('dining_decor');rng=np.random.default_rng(17)
 geom(b,'wood_top','box',[0,0,.0002],[.449,.499,.0002],(.53,.34,.18,1),contype='0',conaffinity='0',group='1',mass='0')
 for i,y in enumerate(np.arange(-.4,.5,.10)):
  geom(b,'plank_seam'+str(i),'box',[0,y,.0005],[.448,.0005,.00015],(.31,.19,.10,1),contype='0',conaffinity='0',group='1',mass='0')
 for i in range(130):
  x,y=rng.uniform([-.4,-.47],[.4,.47]);length=rng.uniform(.015,.06)
  geom(b,'wood_grain'+str(i),'box',[x,y,.0006],[length,.00013,.00008],(.46,.28,.14,.42),contype='0',conaffinity='0',group='1',mass='0')
 geom(b,'linen_runner','box',[.28,0,.001],[.058,.49,.001],(.85,.81,.71,1),contype='0',conaffinity='0',group='1',mass='0')
 geom(b,'plant_pot','cylinder',[.28,.34,.030],[.028,.030],(.90,.87,.80,1),contype='0',conaffinity='0',group='1',mass='0')
 for i in range(9):
  angle=i*2*np.pi/9;geom(b,'leaf'+str(i),'ellipsoid',[.28+.020*np.cos(angle),.34+.020*np.sin(angle),.078+(i%3)*.008],[.018,.011,.026],(.23,.39,.13,1),contype='0',conaffinity='0',group='1',mass='0')
 save(r,b,'dining_decor',.12,.7)
 r,a,b=base('return_tray');geom(b,'base','box',[0,0,.002],[.18,.065,.002],(.50,.37,.24,1))
 for sign in [-1,1]:geom(b,'side'+str(sign),'box',[0,sign*.065,.008],[.18,.002,.006],(.65,.50,.33,1))
 save(r,b,'return_tray',.014,.145)
if __name__=='__main__':main()
