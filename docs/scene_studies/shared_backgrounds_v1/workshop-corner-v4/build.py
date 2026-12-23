from pathlib import Path
import xml.etree.ElementTree as E, numpy as np, shutil,json,sys
import mujoco as mj
from PIL import Image
p=Path(__file__).resolve().parent
r=E.parse(p/'source.xml');a=r.find('asset');w=r.find('worldbody')
for g in list(w.findall('geom')):
 if not g.get('name').startswith(('floor','robot_','pedestal_','task_worktop')):w.remove(g)
def v(x):return ' '.join(str(round(float(t),6)) for t in x)
for tex in ['plywood','white_oak_veneer']:
 Image.open(p/'assets'/(tex+'.jpg')).save(p/'assets'/(tex+'.png'))
for key,f in [('oak','wood'),('plaster','plaster'),('concrete','floor')]:a.find(f"texture[@name='shared_{key}']").set('file',f'assets/derived/{f}.png')
E.SubElement(a,'texture',name='maple',type='2d',file='assets/plywood.png')
E.SubElement(a,'texture',name='oak_light',type='2d',file='assets/white_oak_veneer.png')
for f in ['steel','blue','cardboard']:E.SubElement(a,'texture',name='shop_'+f,type='2d',file='assets/derived/'+f+'.png')
for name,tex,col in [('pine','oak_light','1 .93 .83'),('walnut','shared_oak','.49 .32 .21'),('birch','maple','1 .97 .86'),('iron','shop_steel','.44 .46 .48'),('alloy','shop_steel','.96 .98 1'),('cobalt','shop_blue','.55 .78 1'),('coal','shop_steel','.13 .14 .15'),('paper','shop_cardboard','.95 .87 .76'),('paint','shared_plaster','.92 .92 .91'),('green','shop_steel','.15 .46 .4'),('gold','shop_steel','1 .68 .05'),('scarlet','shop_steel','.85 .13 .07')]:
 E.SubElement(a,'material',name='wc_'+name,texture=tex,rgba=col+' 1',texuniform='true',texrepeat='1 1',specular='.23' if tex=='shop_steel' else '.06',shininess='.38')
def geom(name,t,s,m,solid,**kw):
 E.SubElement(w,'geom',name='shop_'+name,type=t,size=v(s),material='wc_'+m,**({} if solid else dict(contype='0',conaffinity='0')),**kw)
def B(n,x,y,z,X,Y,Z,m='pine',solid=False,**kw):geom(n,'box',(X/2,Y/2,Z/2),m,solid,pos=v((x,y,z)),**kw)
def C(n,x,y,z,X,Y,Z,d,m='iron',solid=False):geom(n,'cylinder',[d/2],m,solid,fromto=v((x,y,z,X,Y,Z)))
def cam(n,at,to,fov):
 z=np.subtract(at,to);z=z/np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
 c=w.find(f"camera[@name='{n}']")
 if c is None:c=E.SubElement(w,'camera',name=n)
 c.attrib.update(pos=v(at),xyaxes=v([*x,*np.cross(z,x)]),fovy=str(fov))
B('back',0,1.82,1.52,8,.12,3.04,'paint',True);B('side',-2.18,0,1.52,.12,3.6,3.04,'paint',True)
w.find("light[@name='warm_key']").attrib.update(directional='false',pos='0 -1.2 2.55',dir='0 .81 -.65',cutoff='76',exponent='1',attenuation='1 .01 .01',diffuse='.48 .47 .45')
w.find("light[@name='window_fill']").attrib.update(diffuse='.34 .36 .38')
r.find('visual/headlight').attrib.update(ambient='.22 .22 .22',diffuse='.19 .19 .19')
B('ceiling',0,0,3.05,8,6,.1,'paint')
for i in range(6):
 x=-2+i*.79;B(f'joist{i}',x,.1,2.9,.084,3.4,.19,'birch')
for i in range(2):
 y=.25+i*1.1;B(f'fixture{i}',-.2,y,2.76,3.1,.16,.075,'iron')
 for j in [-1,1]:C(f'led{i}{j}',-1.7,y+j*.04,2.714,1.3,y+j*.04,2.714,.033,'paint')
# vertical dark boards and pale French cleats
for i in range(17):B(f'plank{i}',-2.035+i*.128,1.735,1.72,.126,.04,1.76,'walnut',True)
for i in range(10):B(f'cleat{i}',-1.01,1.694,1.07+i*.154,2.16,.042,.065,'birch',True)
for i in range(3):
 x=-1.72+i*.7;B(f'carcass{i}',x,1.39,.435,.696,.61,.87,'walnut',True)
 for j in range(5):
  z=.14+j*.157;k=f'{i}_{j}';B('drawer'+k,x,1.067,z,.68,.043,.148,'birch',True)
  B('pull'+k,x,1.02,z+.028,.46,.035,.027,'coal')
  for dx in [-.205,.205]:B('fix'+k+str(dx),x+dx,1.042,z+.028,.024,.04,.025,'coal')
B('counter',-1.02,1.38,.905,2.16,.7,.07,'pine',True)
for i in range(2):
 x=-1.51+i*.99;B('shelf'+str(i),x,1.566,2.158,.96,.24,.036,'pine',True)
 for dx in [-.35,.35]:C('brace'+str(i)+str(dx),x+dx,1.67,1.965,x+dx,1.46,2.14,.022,'coal')
exec((p/'details.py').read_text())
for i in range(3):
 x=-.825+i*.291;B('case'+str(i),x,1.542,2.274,.274,.19,.195,'green' if i==1 else 'iron')
 B('caseband'+str(i),x,1.442,2.322,.274,.012,.014,'coal');B('latch'+str(i),x,1.43,2.322,.046,.018,.045,'alloy')
# chisels and mallets
B('chiselrail',-.47,1.62,1.71,.75,.095,.052,'pine',True)
for i in range(9):
 x=-.795+i*.079;k=str(i)
 B('blade'+k,x,1.56,1.606,.012+.003*i,.009,.218,'alloy')
 for j,(z,h,d,m) in enumerate([(1.705,.026,.032,'iron'),(1.731,.105,.036,'walnut'),(1.836,.016,.041,'iron')]):C('handle'+k+str(j),x,1.56,z,x,1.56,z+h,d,m)
for i in range(5):
 x=-1.88+i*.19;z=1.84-.085*(i%2)
 C('haft'+str(i),x,1.58,z-.38,x,1.58,z,.034,'pine')
 B('mallet'+str(i),x,1.58,z,.157,.079,.081,'iron' if i%2 else 'birch')
 B('hook'+str(i),x,1.64,z-.058,.115,.14,.025,'coal')
# bench lathe
B('bed',-1.125,1.324,1.047,1.35,.194,.074,'green',True)
for i,x in enumerate([-1.69,-.56]):
 B('foot'+str(i),x,1.324,.975,.206,.239,.07,'iron',True)
 B('stock'+str(i),x,1.324,1.19,.185,.19,.214,'green',True)
 C('spindle'+str(i),x-.149,1.324,1.245,x+.149,1.324,1.245,.087,'alloy')
C('blank',-1.54,1.324,1.245,-.709,1.324,1.245,.101,'pine')
for i in range(5):C('turn'+str(i),-1.51+i*.155,1.324,1.245,-1.47+i*.155,1.324,1.245,.132,'birch')
# dust collection and fittings
C('main',.355,1.536,.42,.355,1.536,2.5,.118,'coal',True)
C('feed',.355,1.536,2.49,.355,1.356,2.67,.119,'coal')
C('run',.355,1.356,2.67,.355,-1.5,2.67,.119,'coal')
for i in range(5):C('collar'+str(i),.355,1.536,.64+i*.436,.355,1.536,.676+i*.436,.132,'iron')
for i in range(32):
 t=i/32;u=(i+1)/32
 def pt(t):return [.355+.54*t,1.536-.25*t,.56-.23*np.sin(3*t)]
 C('hose'+str(i),*pt(t),*pt(u),.109 if i%2 else .114,'iron' if i%2 else 'alloy')
# planer
B('planer',.951,1.231,.448,.558,.54,.815,'paint',True)
B('skirt',.951,1.231,.065,.59,.57,.13,'coal',True)
B('machine_table',.951,1.225,.885,1.23,.461,.066,'iron',True)
B('machined',.951,1.225,.927,1.232,.464,.018,'alloy',True)
B('fence',.951,1.416,1.012,1.13,.039,.152,'alloy',True)
B('guard',.961,1.161,.958,.139,.34,.041,'gold')
B('switch',.867,.947,.719,.124,.038,.098,'coal')
for i,m in enumerate(['scarlet','green']):C('button'+str(i),.836+.06*i,.926,.72,.836+.06*i,.895,.72,.045,m)
for i in range(10):B('vent'+str(i),1.115,.957,.29+i*.018,.14,.014,.008,'iron')
for i,(z,h,d,m) in enumerate([(.06,.36,.38,'iron'),(.42,.075,.41,'coal'),(.495,.124,.387,'gold'),(.619,.025,.205,'coal')]):
 C('vac'+str(i),1.814,1.05,z,1.814,1.05,z+h,d,m,True)
for i in [-1,1]:
 for j in [-1,1]:C('caster'+str(i)+str(j),1.814+i*.124,1.05+j*.12,0,1.814+i*.124,1.05+j*.12,.06,.061,'coal')
for i in range(7):
 B('board'+str(i),-2.02+i*.046,.44,1.014-i*.041,.043,.166,2.028-i*.082,'pine' if i%2 else 'birch',True)
cam('overview',(1.35,-3.56,2.05),(-.09,.81,1.22),39)
cam('clamps',(2.02,-.68,1.64),(1.04,1.41,1.39),51)
cam('lathe',(-.12,.07,1.78),(-1.12,1.44,1.61),48)
w.find("geom[@name='task_worktop_top']").set('material','wc_pine')
exec((p/'station.py').read_text())
from apply_finishes import apply
apply(r)
E.indent(r);r.write(p/'workshop.xml')
m=mj.MjModel.from_xml_path(str(p/'workshop.xml'));d=mj.MjData(m)
for n,q in json.loads((p/'robot_initial.json').read_text()).items():d.joint(n).qpos[0]=q
for i in range(m.nu):d.ctrl[i]=d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]]
mj.mj_forward(m,d)
o=mj.MjvOption();o.geomgroup[3]=0
with mj.Renderer(m,900,1440,max_geom=4000) as ren:
 for name in ['bench','brush_detail','driver_detail','finishes','tools','overview','clamps','lathe','task_camera','side_camera','robot0_eye_in_hand']:
  ren.update_scene(d,camera=name,scene_option=o);Image.fromarray(ren.render()).save(p/(name+'.jpg'),quality=95)
for i in range(500):mj.mj_step(m,d)
print(m.ngeom,d.ncon,d.warning.number)
