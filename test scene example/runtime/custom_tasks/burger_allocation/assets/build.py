"""Graspable rigid burger props; metres, local origin at the support plane."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
ROOT=Path(__file__).resolve().parent
HEIGHTS={'bottom':.018,'top':.024,'meat':.016,'vegetable':.012}
WIDTHS={'small':.018,'equal':.0225,'large':.027}
def v(x):return ' '.join(f'{a:.7g}' for a in x)
def base(name):
 r=E.Element('mujoco',model=name);E.SubElement(r,'compiler',angle='radian');a=E.SubElement(r,'asset');b=E.SubElement(E.SubElement(E.SubElement(r,'worldbody'),'body'),'body',name='object');return r,a,b
def geom(b,name,kind,pos,size,color,visual=False,**kw):
 d=dict(name=name,type=kind,pos=v(pos),rgba=v(color),group='1' if visual else '0',friction='1.4 .005 .0001',solref='.008 1')
 if size is not None:d['size']=v(size)
 d.update(dict(contype='0',conaffinity='0',mass='0') if visual else dict(density='400'));d.update(kw);E.SubElement(b,'geom',**d)
def finish(r,b,name,h,radius,grasp=None):
 for n,p in [('bottom_site',[0,0,0]),('top_site',[0,0,h]),('horizontal_radius_site',[radius,0,0]),('grasp',grasp if grasp is not None else [0,0,.008 if name=='top' else h/2+.004])]:E.SubElement(b,'site',name=n,pos=v(p),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')
def build():
 rng=np.random.default_rng(221)
 for kind in ('bottom','top'):
  r,a,b=base(kind);h=HEIGHTS[kind]
  profile=[(0,.91),(.003,1.),(h-.004,1.),(h,.87)] if kind=='bottom' else [(0,1.),(.006,1.),(.017,.85),(.024,.25)]
  points=[[.034*scale*np.cos(t),.034*scale*np.sin(t),z] for z,scale in profile for t in np.linspace(0,2*np.pi,32,endpoint=False)]
  E.SubElement(a,'mesh',name='bun',vertex=v(np.ravel(points)))
  geom(b,'bun','mesh',[0,0,0],None,(.72,.35,.095,1),mesh='bun',density='230')
  if kind=='bottom':geom(b,'crumb','cylinder',[0,0,h+.0001],[.029,.0001],(.95,.78,.49,1),True)
  else:
   for j in range(35):
    xy=rng.uniform(-.024,.024,2)
    if np.linalg.norm(xy)>.025:continue
    z=.024-.007*max(0,(np.linalg.norm(xy)-.0085)/.0204)
    geom(b,'sesame'+str(j),'ellipsoid',[*xy,z+.0004],[.0016,.00065,.00045],(.98,.9,.66,1),True,euler=v([0,0,rng.uniform(0,6.28)]))
  finish(r,b,kind,h,.035)
 for kind in ('meat','vegetable'):
  for label,width in WIDTHS.items():
   r,a,b=base(kind+'_'+label);h=HEIGHTS[kind];color=(.37,.13,.075,1) if kind=='meat' else (.21,.48,.065,1)
   # Flat support/pinch faces; the visible width scales the physical portion volume.
   geom(b,'portion','box',[0,0,h/2],[.021,width/2,h/2],color,density='650' if kind=='meat' else '250')
   if kind=='meat':
    for j in range(4):geom(b,'grill'+str(j),'box',[-.015+j*.01,0,h+.00015],[.0008,width*.43,.00015],(.17,.065,.035,1),True)
    for j in range(26):
     xy=rng.uniform([-.020,-width*.46],[.020,width*.46]);geom(b,'browning'+str(j),'ellipsoid',[*xy,h+.00015],[.0012,.0008,.0002],(.49,.22,.10,1),True)
   else:
    for j in range(8):
     x=-.019+j*.0054
     geom(b,'leaf_fold'+str(j),'ellipsoid',[x,0,h],[.0036,width*.51,.0013],(.30+(j%2)*.06,.60,.10,1),True)
    geom(b,'vein','capsule',[0,0,h+.001],[.0006,.018],(.63,.77,.22,1),True,euler=v([0,np.pi/2,0]))
   finish(r,b,kind+'_'+label,h,.028)
 for name,width,depth,color in [('plate',.13,.13,(.86,.92,.92,1)),('tray',.15,.24,(.30,.38,.40,1)),('bread_board',.15,.24,(.55,.33,.16,1))]:
  r,a,b=base(name);geom(b,'floor','box',[0,0,.003],[width/2,depth/2,.003],color)
  for s in (-1,1):
   geom(b,'rim_x'+str(s),'box',[s*(width/2-.002),0,.005],[.002,depth/2,.005],color)
   geom(b,'rim_y'+str(s),'box',[0,s*(depth/2-.002),.005],[width/2,.002,.005],color)
  finish(r,b,name,.01,max(width,depth)/2)
if __name__=='__main__':build()
