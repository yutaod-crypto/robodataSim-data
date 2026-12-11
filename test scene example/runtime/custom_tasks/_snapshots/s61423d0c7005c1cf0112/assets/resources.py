"""Geometrically visible size variants and one finite shared sauce bottle."""
import xml.etree.ElementTree as E
import numpy as np
from .build import ROOT,base,geom,finish,v

def stretch(source,target,factor,pivot=0.):
 root=E.parse(ROOT/(source+'.xml')).getroot()
 for mesh in root.findall('asset/mesh'):
  vertices=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3);vertices[:,0]=pivot+(vertices[:,0]-pivot)*factor;mesh.set('vertex',v(vertices.ravel()))
 for g in root.findall('.//geom'):
  # Seam stays at the original cut plane; mesh transforms are embedded above.
  if g.get('name')=='seam':continue
  pos=np.fromstring(g.get('pos','0 0 0'),sep=' ')
  pos[0]=pos[0]*factor if g.get('type')=='mesh' else pivot+(pos[0]-pivot)*factor
  g.set('pos',v(pos))
  if g.get('type')!='mesh' and g.get('size'):
   size=np.fromstring(g.get('size'),sep=' ')
   if g.get('type') in ('box','ellipsoid'):size[0]*=factor;g.set('size',v(size))
  if g.get('mass') and float(g.get('mass'))>0:g.set('mass',str(float(g.get('mass'))*factor))
 for site in root.findall('.//site'):
  if site.get('name')=='grasp':
   p=np.fromstring(site.get('pos'),sep=' ');p[0]=pivot+(p[0]-pivot)*factor;site.set('pos',v(p))
  if site.get('name')=='horizontal_radius_site':site.set('pos',v([.10,0,0]))
 E.indent(root);E.ElementTree(root).write(ROOT/(target+'.xml'),encoding='unicode')
def build():
 for tag,factor in [('small',.6),('large',1.4)]:
  stretch('sandwich_bread','sandwich_bread_'+tag,factor)
  for food,prefix in [('meat','patty'),('vegetable','vegetable_strip')]:
   for side,sign in [('left',-1),('right',1)]:stretch(prefix+'_'+side,prefix+'_'+side+'_'+tag,factor,sign*.0011)
 r,a,b=base('sauce_bottle');color=(.75,.84,.87,.24)
 geom(b,'bottom','cylinder',[0,0,.003],[.014,.003],color,mass='.012')
 for j,t in enumerate(np.linspace(0,2*np.pi,24,endpoint=False)):
  geom(b,'wall'+str(j),'box',[.013*np.cos(t),.013*np.sin(t),.034],[.001,.00185,.028],color,mass='.001',euler=v([0,0,t]))
 geom(b,'shoulder','cylinder',[0,0,.066],[.014,.004],(.88,.89,.86,1),mass='.006')
 geom(b,'neck','cylinder',[0,0,.077],[.005,.007],(.88,.89,.86,1),mass='.004')
 geom(b,'nozzle','cylinder',[0,0,.089],[.0025,.005],(.91,.68,.21,1),mass='.002')
 geom(b,'liquid','cylinder',[0,0,.019],[.0118,.015],(.88,.34,.055,.93),True)
 for ml in (4,8,12):
  height=.006+ml*1e-6/(np.pi*.012**2)
  geom(b,'mark'+str(ml),'box',[.0141,0,height],[.0003,.007,.00045],(.15,.22,.24,1),True)
 E.SubElement(b,'site',name='mouth',pos='0 0 .094',size='.001',rgba='0 0 0 0')
 finish(r,b,'sauce_bottle',.094,.016,grasp=[0,0,.045])
if __name__=='__main__':build()
