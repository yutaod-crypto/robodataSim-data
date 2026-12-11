"""A rectangular meat or folded-lettuce strip with one predefined separable seam and a graspable kitchen knife."""
import xml.etree.ElementTree as E
import numpy as np
from .build import base,geom,finish,v
RADIUS=.067 # bounding radius of one rectangular portion
HEIGHT=.018
GAP=.0022

def build():
 rng=np.random.default_rng(883)
 for food in ('meat','vegetable'):
  h=HEIGHT if food=='meat' else .012
  depth=.056 if food=='meat' else .054
  color=(.36,.145,.065,1) if food=='meat' else (.20,.44,.065,1)
  for side,sign in [('left',-1),('right',1)]:
   name=('patty_' if food=='meat' else 'vegetable_strip_')+side
   r,a,b=base(name)
   # Straight inner cut face; rounded outer corners, flat gripping/support faces.
   outline=[(GAP/2,-depth/2),(.053,-depth/2),(.058,-depth/2+.003),(.060,-depth/2+.008),(.060,depth/2-.008),(.058,depth/2-.003),(.053,depth/2),(GAP/2,depth/2)]
   points=[]
   for z,f in [(0,.96),(.002,1.),(h-.003,1.),(h,.96)]:
    for x,y in outline:points.append([sign*(GAP/2+(x-GAP/2)*f),y*f,z])
   E.SubElement(a,'mesh',name='portion',vertex=v(np.ravel(points)))
   geom(b,'meat' if food=='meat' else 'leaf_stack','mesh',[0,0,0],None,color,mesh='portion',density='650' if food=='meat' else '250')
   face=(.53,.29,.17,1) if food=='meat' else (.52,.69,.18,1)
   geom(b,'cut_face','box',[sign*(GAP/2+.00004),0,h/2],[.00005,depth/2-.004,h/2-.002],face,True)
   if food=='meat':
    for j in range(85):
     x=rng.uniform(GAP/2+.001,.056)*sign;y=rng.uniform(-depth/2+.004,depth/2-.004)
     c=[(.26,.09,.035,1),(.47,.24,.10,1),(.61,.35,.17,1)][j%3]
     geom(b,'texture'+str(j),'ellipsoid',[x,y,h+.0001],[rng.uniform(.0005,.0018),rng.uniform(.0005,.0013),.0005],c,True)
    for j,y in enumerate((-.018,-.006,.006,.018)):
     geom(b,'sear'+str(j),'box',[sign*.029,y,h+.0002],[.027,.0011,.0002],(.20,.065,.025,1),True)
   else:
    for j in range(9):
     x=sign*(.004+j*.0061)
     geom(b,'leaf_fold'+str(j),'ellipsoid',[x,0,h],[.004,depth*.48,.0012],(.26+.018*(j%3),.54+.018*(j%3),.08,1),True)
    for j in range(4):
     y=(j-1.5)*.012
     geom(b,'vein'+str(j),'capsule',[sign*.03,y,h+.001],[.00055,.024],(.56,.72,.20,1),True,euler=v([0,np.pi/2,0]))
   if side=='left':geom(b,'seam','box',[0,0,h-.0015],[.00075,depth/2-.002,.0015],color,mass='0')
   finish(r,b,name,h,.067,grasp=[sign*(.060+GAP/2)/2,0,h/2+.004])
 # Square sandwich bread, no bun dome. Rounded corners and toasted crust.
 r,a,b=base('sandwich_bread')
 from custom_tasks.mapping_memory.assets.food_shapes import rounded_outline,mesh,shape,detail
 outline=rounded_outline(.035,.033,.007)
 mesh(r,'crust_shape',outline,0,.015);shape(b,'crust','crust_shape',(.58,.29,.085,1),.028)
 mesh(r,'crumb_shape',[(x*.89,y*.89) for x,y in outline],.0001,.0152);shape(b,'crumb','crumb_shape',(.95,.82,.56,1))
 for j in range(60):
  xy=rng.uniform([-.027,-.025],[.027,.025]);detail(b,'pore'+str(j),[*xy,.01535],[.0009,.0007,.00012],(.80,.64,.38,1))
 finish(r,b,'sandwich_bread',.015,.048)
 r,a,b=base('sandwich_board')
 geom(b,'deck','box',[0,0,.003],[.10,.11,.003],(.58,.38,.21,1))
 finish(r,b,'sandwich_board',.006,.15)
 r,a,b=base('knife')
 # Blade edge at z=0, long direction y, knife plane yz. Handle remains clear of food.
 geom(b,'blade','box',[0,.004,.020],[.0007,.066,.020],(.69,.73,.76,1),mass='.055')
 geom(b,'edge','box',[0,.004,.001],[.00072,.066,.001],(.90,.92,.94,1),True)
 geom(b,'bolster','box',[0,-.067,.027],[.005,.009,.010],(.50,.55,.59,1),mass='.008')
 geom(b,'handle','box',[0,-.105,.027],[.009,.033,.009],(.085,.14,.18,1),mass='.030',friction='2 .006 .0001')
 for j in (-1,1):geom(b,'rivet'+str(j),'sphere',[0,-.105+j*.018,.0361],[.002],(.77,.80,.82,1),True)
 E.SubElement(b,'site',name='handle_grip',pos='0 -.105 .027',size='.002',rgba='0 0 0 0')
 E.SubElement(b,'site',name='cut_edge',pos='0 .004 0',size='.002',rgba='0 0 0 0')
 finish(r,b,'knife',.04,.14,grasp=[0,-.105,.027])
 r,a,b=base('cutting_board')
 geom(b,'deck','box',[0,0,.008],[.11,.10,.008],(.57,.36,.19,1))
 for j in range(15):geom(b,'grain'+str(j),'box',[-.105+j*.015,0,.0161],[.00025,.095,.00008],(.43,.25,.12,1),True)
 for sign in (-1,1):geom(b,'foot'+str(sign),'box',[sign*.075,0,.002],[.009,.08,.002],(.18,.20,.20,1))
 finish(r,b,'cutting_board',.016,.15)
 # Flat, non-clamping stand supports the vertical blade while its handle is pinched.
 r,a,b=base('knife_stand')
 geom(b,'base','box',[0,0,.003],[.023,.15,.003],(.24,.30,.32,1))
 for sign in (-1,1):geom(b,'guide'+str(sign),'box',[sign*.004,0,.012],[.002,.05,.009],(.30,.36,.38,1))
 finish(r,b,'knife_stand',.021,.16)
if __name__=='__main__':build()
