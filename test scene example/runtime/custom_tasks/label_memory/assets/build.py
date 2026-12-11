"""Task 11 prototype: physical shell, underside labels, spring-button station."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=((.15,.48,.85,1),(.92,.53,.10,1),(.60,.29,.73,1))
def v(x):return ' '.join(map(str,x))
def base(name):
 r=E.Element('mujoco',model=name);E.SubElement(r,'compiler',angle='radian',autolimits='true')
 b=E.SubElement(E.SubElement(E.SubElement(r,'worldbody'),'body'),'body',name='object');return r,b
def geom(b,name,pos,size,color,visual=False,**kw):
 a=dict(name=name,type='box',pos=v(pos),size=v(size),rgba=v(color),group='1' if visual else '0',friction='1.5 .006 .0001')
 a.update(dict(contype='0',conaffinity='0',mass='0') if visual else dict(density='350',solref='.008 1'));a.update(kw);return E.SubElement(b,'geom',**a)
def save(r,b,name,h,radius):
 for n,p in [('bottom_site',[0,0,0]),('top_site',[0,0,h]),('horizontal_radius_site',[radius,0,0])]:E.SubElement(b,'site',name=n,pos=v(p),size='.001',rgba='0 0 0 0')
 E.indent(r);E.ElementTree(r).write(ROOT/(name+'.xml'),encoding='unicode')
def rounded_mesh():
 vertices=[];n=32
 for z,shrink in [(0.006,.003),(.010,0),(.032,0),(.036,.003)]:
  for cx,cy,start in [(1,1,0),(-1,1,90),(-1,-1,180),(1,-1,270)]:
   for a in np.linspace(start,start+90,8):
    rad=np.deg2rad(a);vertices.append([cx*(.04-.006-shrink)+.006*np.cos(rad),cy*(.028-.006-shrink)+.006*np.sin(rad),z])
 faces=[]
 for layer in range(3):
  for i in range(n):j=(i+1)%n;faces.extend([[layer*n+i,layer*n+j,(layer+1)*n+j],[layer*n+i,(layer+1)*n+j,(layer+1)*n+i]])
 for i in range(1,n-1):faces.extend([[0,i+1,i],[3*n,3*n+i,3*n+i+1]])
 return vertices,faces

def mark(b,prefix,z,color,underside=False):
 geom(b,prefix+'_white',[0,0,z],[.020,.014,.00025],(.96,.96,.91,1),True)
 geom(b,prefix+'_ink',[0,0,z+(-.0003 if underside else .0003)],[.009,.009,.0001],color,True)
 # Neutral barcode lines, identical for every class; no identity encoded outside mark.
 for i in range(5):geom(b,prefix+'_barcode'+str(i),[.014,-.009+i*.004,z+(-.0003 if underside else .0003)],[.002,.0006,.0001],(.17,.20,.22,1),True)
def build():
 vertices,faces=rounded_mesh()
 r,b=base('inspection_package');asset=E.SubElement(r,'asset');E.SubElement(asset,'mesh',name='housing',vertex=v(np.array(vertices).ravel()),face=v(np.array(faces).ravel()))
 geom(b,'housing',[0,0,0],[],(.64,.68,.71,1),type='mesh',mesh='housing',mass='.085')
 # Closed base skirt conceals the recessed underside label from grazing views.
 for sign in [-1,1]:
  geom(b,'skirt_x'+str(sign),[sign*.037,0,.004],[.002,.024,.004],(.25,.29,.33,1),mass='.003')
  geom(b,'skirt_y'+str(sign),[0,sign*.025,.004],[.035,.002,.004],(.25,.29,.33,1),mass='.003')
  for i in range(4):geom(b,'grip_rib'+str(sign)+'_'+str(i),[-.019+i*.012,sign*.0281,.021],[.002,.0003,.006],(.30,.34,.38,1),True)
 geom(b,'lid_inset',[0,0,.0361],[.026,.019,.0002],(.76,.79,.80,1),True)
 for x in [-.028,.028]:
  for y in [-.017,.017]:geom(b,'screw'+str(x)+str(y),[x,y,.0354],[.002,.0005],(.27,.30,.32,1),True,type='cylinder')
 mark(b,'hidden_label',.005,COLORS[0],True)
 E.SubElement(b,'site',name='grasp',pos='0 0 .022',size='.002',rgba='0 0 0 0')
 save(r,b,'package',.037,.05)
 r,b=base('inspection_pad');geom(b,'base',[0,0,.004],[.064,.061,.004],(.21,.27,.32,1))
 geom(b,'soft_mat',[0,0,.0085],[.053,.050,.0005],(.55,.60,.63,1),True)
 for x in [-1,1]:
  for y in [-1,1]:
   geom(b,'cornerx'+str(x)+str(y),[x*.040,y*.040,.0092],[.009,.001,.0002],(.89,.90,.85,1),True)
   geom(b,'cornery'+str(x)+str(y),[x*.048,y*.032,.0092],[.001,.009,.0002],(.89,.90,.85,1),True)
 save(r,b,'inspection_pad',.01,.09)
 r,b=base('test_station');geom(b,'foot',[0,0,.008],[.096,.068,.008],(.12,.16,.21,1))
 geom(b,'blue_housing',[0,0,.024],[.090,.062,.016],(.12,.33,.52,1))
 # A passive spring platter; equilibrium deflection measures supported load.
 platter=E.SubElement(b,'body',name='platter',pos='-.021 0 .052')
 E.SubElement(platter,'joint',name='scale_slide',type='slide',axis='0 0 1',range='-.005 0',stiffness='450',springref='0',damping='2.5',armature='.00005')
 geom(platter,'weighing_surface',[0,0,0],[.052,.044,.004],(.69,.73,.76,1),mass='.025')
 E.SubElement(platter,'site',name='weighing_center',pos='0 0 .004',size='.002',rgba='0 0 0 0')
 geom(b,'display_bezel',[.064,0,.0408],[.020,.039,.001],(.12,.16,.19,1),True)
 geom(b,'display_glass',[.064,0,.042],[.017,.035,.0003],(.055,.16,.14,1),True)
 # Simple LCD-like neutral scale display; does not encode hidden class.
 for digit in range(3):
  for k,(dx,dy,sx,sy) in enumerate([(0,.005,.003,.0006),(0,0,.003,.0006),(0,-.005,.003,.0006),(-.003,.0025,.0006,.0025),(.003,.0025,.0006,.0025),(-.003,-.0025,.0006,.0025),(.003,-.0025,.0006,.0025)]):
   geom(b,'digit_'+str(digit)+'_'+str(k),[.064+dx,(digit-1)*.016+dy,.0425],[sx,sy,.00015],(.52,.76,.65,1),True)
 save(r,b,'station',.056,.12)
 for i,color in enumerate(COLORS):
  r,b=base('sorting_tray');geom(b,'base',[0,0,.003],[.071,.091,.003],(.24,.29,.34,1))
  geom(b,'liner',[0,0,.0063],[.062,.082,.0003],(.82,.83,.79,1),True)
  for sign in [-1,1]:
   geom(b,'wallx'+str(sign),[sign*.068,0,.011],[.003,.091,.008],color)
   geom(b,'wally'+str(sign),[0,sign*.088,.011],[.065,.003,.008],color)
  badge=E.SubElement(b,'body',name='legend',pos='0 .067 0');mark(badge,'legend',.007,color)
  save(r,b,'tray_'+str(i),.019,.10)
if __name__=='__main__':build()
