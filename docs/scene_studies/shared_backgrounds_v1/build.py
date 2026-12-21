"""Build portable background MJCFs. No task states, scoring, or trajectories modified."""
import argparse, copy, json, shutil, xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
from PIL import Image
P=argparse.ArgumentParser();P.add_argument('--source',type=Path,required=True);P.add_argument('--out',type=Path,required=True);a=P.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
assets=out/'assets'; assets.mkdir(exist_ok=True)
for kind in ('robot','scene'):
 srcassets=a.source/'assets' if (a.source/'assets').exists() else a.source.parent/'assets'
 if (srcassets/kind).resolve() != (assets/kind).resolve():shutil.copytree(srcassets/kind,assets/kind,dirs_exist_ok=True)
shutil.copy2(a.source/'robot_initial.json',out/'robot_initial.json')
shutil.copy2(a.source/'LICENSE.robosuite',out/'LICENSE.robosuite')
# Deterministic authored texture images; not external photographs.
rng=np.random.default_rng(42); x,y=np.meshgrid(np.arange(512),np.arange(512)); noise=rng.normal(0,1,(512,512))
for name,base,signal in [('oak',(175,139,95),2*np.sin(y*.13+2*np.sin(x*.008))+1.5*np.sin(y*.73+x*.006)+noise*2),('plaster',(219,216,207),noise*2),('concrete',(139,145,147),noise*3),('cardboard',(170,132,85),noise*4)]:
 im=np.clip(np.array(base)[None,None,:]+signal[:,:,None],0,255).astype('uint8');Image.fromarray(im).save(assets/(name+'.png'))
profile={'key_diffuse':[.62,.59,.54],'key_ambient':[.16,.16,.16],'fill_diffuse':[.38,.42,.48],'headlight_ambient':[.22,.22,.22],'headlight_diffuse':[.15,.15,.15],'shadow_size':4096,'samples':4}
if (out/'appearance.json').exists():profile=json.loads((out/'appearance.json').read_text())
else:(out/'appearance.json').write_text(json.dumps(profile,indent=2))
def vec(v):return ' '.join(str(round(float(x),7)) for x in v)
def elem(p,t,**kw):return E.SubElement(p,t,{k:vec(v) if isinstance(v,(list,tuple,np.ndarray)) else str(v) for k,v in kw.items()})
def box(w,n,p,s,mat='cream',**kw):return elem(w,'geom',name=n,type='box',pos=p,size=s,material=mat,**kw)
def rod(w,n,p1,p2,r=.009,mat='metal'):
 return elem(w,'geom',name=n,type='capsule',fromto=list(p1)+list(p2),size=str(r),material=mat)
def camera(w,n,pos,target,fovy=52):
 z=np.array(pos)-target;z/=np.linalg.norm(z);xx=np.cross([0,0,1],z);xx/=np.linalg.norm(xx);yy=np.cross(z,xx)
 elem(w,'camera',name=n,pos=pos,xyaxes=list(xx)+list(yy),fovy=fovy)
def cabinet(w,n,x,y,width=.75,height=.86,depth=.55,color='sage',drawers=False):
 box(w,n+'_body',(x,y,height/2+.06),(width/2,depth/2,height/2),color)
 box(w,n+'_plinth',(x,y,.04),(width/2-.025,depth/2-.025,.04),'dark')
 box(w,n+'_top',(x,y,height+.08),(width/2+.025,depth/2+.025,.025),'wood')
 for j in range(4 if drawers else 2):
  z=.15+(j+.5)*(height-.12)/4 if drawers else height*.52+.06
  xx=x if drawers else x+(j-.5)*(width/2)
  sx=width/2-.015 if drawers else width/4-.012; sz=(height-.12)/8-.007 if drawers else height/2-.065
  box(w,n+f'_front{j}',(xx,y-depth/2-.012,z),(sx,.018,sz),color)
  # inset panel and raised perimeter, readable door construction
  box(w,n+f'_inset{j}',(xx,y-depth/2-.032,z),(sx-.035,.004,max(.012,sz-.035)),color)
  hz=z+sz-.04;rod(w,n+f'_handle{j}',(xx-.065,y-depth/2-.058,hz),(xx+.065,y-depth/2-.058,hz),.006)
def table(w,n,x,y,sx=.76,sy=.46,h=.88):
 box(w,n+'_top',(x,y,h-.025),(sx,sy,.025),'wood')
 for dx in [-sx+.07,sx-.07]:
  for dy in [-sy+.07,sy-.07]:
   box(w,n+f'_leg{dx}{dy}',(x+dx,y+dy,(h-.05)/2),(.027,.027,(h-.05)/2),'dark')
 for dy in [-sy+.06,sy-.06]:box(w,n+f'_apron{dy}',(x,y+dy,h-.10),(sx-.04,.025,.05),'dark')
def shelf(w,n,x,y,width=1.0,h=1.9,mat='wood'):
 for dx in [-width/2,width/2]:box(w,n+f'_upright{dx}',(x+dx,y,h/2),(.025,.20,h/2),mat)
 box(w,n+'_back',(x,y+.19,h/2),(width/2,.012,h/2),'cream')
 for j in range(5):box(w,n+f'_shelf{j}',(x,y,.08+j*(h-.13)/4),(width/2,.21,.018),mat)
def newbase(kitchen=False):
 r=E.parse(a.source/'scene.xml').getroot();r.set('model','HorizonLogic shared background')
 w=r.find('worldbody')
 for e in list(w):
  keep=(e.tag=='body' and e.get('name')=='robot0_base') or (kitchen and e.tag=='geom')
  if not keep:w.remove(e)
 # Backgrounds contain robot only: no dishwasher actuated bodies, bowls or task props.
 if not kitchen:
  r.find('worldbody/body').set('pos','-.76 0 .912')
 vis=r.find('visual');vis.find('global').set('offwidth','1600');vis.find('global').set('offheight','1000')
 head=vis.find('headlight');head.set('ambient',vec(profile['headlight_ambient']));head.set('diffuse',vec(profile['headlight_diffuse']))
 elem(vis,'quality',shadowsize=profile['shadow_size'],offsamples=profile['samples'])
 ast=r.find('asset')
 for name in ('oak','plaster','concrete','cardboard'):
  elem(ast,'texture',name='shared_'+name,type='2d',file='assets/'+name+'.png')
 for name,rgb,tex,spec in [('wood',[.95,.91,.83],'oak',.18),('wall',[.95,.95,.95],'plaster',.04),('floor',[.85,.85,.85],'concrete',.08),('kraft',[1,1,1],'cardboard',.05),('sage',[.30,.43,.40],None,.2),('cream',[.79,.78,.71],None,.15),('metal',[.60,.64,.67],None,.48),('dark',[.10,.13,.15],None,.15),('blue',[.18,.30,.40],None,.2),('rubber',[.16,.20,.20],None,.03),('glass',[.65,.79,.85],None,.35),('light',[1,.96,.83],None,.1)]:
  e=elem(ast,'material',name=name,rgba=rgb+[1],specular=spec,shininess=.28)
  if tex:e.set('texture','shared_'+tex);e.set('texrepeat','2 2');e.set('texuniform','true')
  if name=='light':e.set('emission','.4')
 elem(w,'light',name='warm_key',pos=[-1.3,-1.5,2.8],dir=[.3,.5,-1],directional='true',diffuse=profile['key_diffuse'],ambient=profile['key_ambient'],castshadow='true')
 elem(w,'light',name='window_fill',pos=[1,-.5,2.5],dir=[-.5,.4,-1],directional='true',diffuse=profile['fill_diffuse'],castshadow='false')
 elem(w,'light',name='back_fill',pos=[-.5,1.5,2.4],dir=[0,-.5,-1],directional='true',diffuse=[.25,.25,.25],castshadow='false')
 return r,w

def room(w,window=True):
 box(w,'floor',(0,0,-.045),(8,8,.045),'floor')
 box(w,'rear_wall',(0,1.8,2.0),(5,.055,2.0),'wall');box(w,'side_wall',(-2.4,0,2.0),(.055,5,2.0),'wall')
 box(w,'skirting',(0,1.73,.06),(2.7,.025,.06),'cream')
 # Window with perimeter and mullions on rear wall
 if window:
  box(w,'window_glass',(.9,1.735,1.85),(.64,.012,.49),'glass')
  for x1 in [.24,.9,1.56]:box(w,'window_vertical'+str(x1),(x1,1.70,1.85),(.025,.027,.51),'cream')
  for z1 in [1.34,2.36]:box(w,'window_horizontal'+str(z1),(.9,1.70,z1),(.68,.03,.025),'cream')
  box(w,'window_sill',(.9,1.64,1.32),(.71,.10,.027),'wood')
 # Physical robot pedestal support, top matches existing robot mount height.
 box(w,'robot_pedestal',(-.76,0,.42),(.105,.12,.42),'dark')
 box(w,'robot_mount_plate',(-.76,0,.886),(.16,.16,.026),'metal')
 box(w,'pedestal_foot',(-.76,0,.025),(.30,.27,.025),'dark')
 table(w,'task_worktop',.18,0,.63,.50,.84)

def workbench(w,packing=False):
 room(w)
 cabinet(w,'rear_drawers',-.9,1.35,.8,.84,.6,'blue',True);cabinet(w,'rear_cupboard',-.07,1.35,.8,.84,.6,'blue')
 box(w,'pegboard',(-.85,1.70,1.60),(.55,.025,.45),'wood')
 for i in range(15):
  for j in range(11):
   # Surface disks model perforations visually, no hidden task geometry.
   elem(w,'geom',name=f'peg_hole_{i}_{j}',type='cylinder',pos=[-1.33+i*.069,1.672,1.22+j*.075],size='.005 .001',quat='.7071068 .7071068 0 0',material='dark',contype='0',conaffinity='0')
 box(w,'task_mat',(.2,.0,.844),(.40,.30,.004),'rubber')
 shelf(w,'supply_shelf',2.14,1.36,.77,2.1,'metal')
 if packing:
  # Shelves contain folded cartons, a physical roll and label printer.
  for j in range(3):
   for i in range(3):box(w,f'folded_carton{i}_{j}',(2.14,1.35,.12+j*.49+i*.016),(.31,.16,.006),'kraft')
  box(w,'printer_body',(-.85,1.26,1.02),(.13,.12,.10),'cream')
  box(w,'printer_slot',(-.85,1.131,1.01),(.10,.004,.012),'dark')
  box(w,'label_strip',(-.85,1.06,.93),(.065,.12,.002),'cream')
  for xx in [-.26,.23]:box(w,'roll_stand'+str(xx),(xx,1.3,1.09),(.02,.06,.17),'metal')
  elem(w,'geom',name='packing_paper_roll',type='cylinder',pos=[-.015,1.3,1.15],size='.10 .25',quat='.7071068 0 .7071068 0',material='kraft')
 else:
  # Recognizable screwdrivers on pegboard, clear of manipulation workspace.
  for i in range(4):
   x=-1.05+i*.15;rod(w,f'tool_shaft{i}',(x,1.61,1.38),(x,1.61,1.57),.008,'metal');rod(w,f'tool_handle{i}',(x,1.61,1.57),(x,1.61,1.69),.024,'blue')
  for j in range(3):
   box(w,f'storage_bin_bottom{j}',(2.14,1.32,.12+j*.50),(.29,.15,.015),'blue')
   for dx in [-.28,.28]:box(w,f'storage_bin_side{j}{dx}',(2.14+dx,1.32,.19+j*.50),(.014,.15,.08),'blue')
   box(w,f'storage_bin_back{j}',(2.14,1.46,.19+j*.5),(.29,.014,.08),'blue')
  box(w,'inspection_lamp_base',(-.3,1.3,.93),(.10,.09,.018),'dark')
  rod(w,'lamp_stem',(-.3,1.3,.95),(-.3,1.3,1.27),.012)
  box(w,'lamp_head',(-.3,1.24,1.29),(.16,.06,.025),'dark');box(w,'lamp_diffuser',(-.3,1.24,1.26),(.14,.05,.005),'light')

def home(w):
 room(w,False);cabinet(w,'entry_dresser',.25,1.35,1.3,.87,.55,'cream',True);shelf(w,'storage_cubbies',-1.17,1.4,.92,1.94,'wood')
 for z in [.31,.77,1.23,1.69]:box(w,'cubby_divider'+str(z),(-1.17,1.4,z),(.018,.20,.21),'wood')
 box(w,'mirror_frame',(.3,1.70,1.69),(.49,.03,.51),'wood');box(w,'mirror_panel',(.3,1.66,1.69),(.45,.008,.47),'glass')
 # Wall coat rail and bent hooks, an actual household background.
 box(w,'coat_rail',(1.63,1.71,1.72),(.40,.03,.055),'wood')
 for i in range(4):
  xx=1.34+i*.19;rod(w,f'hook{i}',(xx,1.67,1.72),(xx,1.57,1.65),.009);rod(w,f'hook_tip{i}',(xx,1.57,1.65),(xx,1.55,1.70),.009)
 table(w,'entry_bench',1.5,1.15,.48,.25,.47)
 box(w,'bench_cushion',(1.5,1.15,.50),(.46,.235,.03),'sage')

def prune(r):
 ast=r.find('asset');used=set()
 for e in r.iter():
  if e not in list(ast):
   for k in ['mesh','material','texture']: 
    if e.get(k):used.add(e.get(k))
 for e in ast:
  if e.get('name') in used and e.get('texture'):used.add(e.get('texture'))
 for e in list(ast):
  if e.get('name') not in used and e.get('type')!='skybox':ast.remove(e)

def kitchen(w,prep=False):
 # Existing architected kitchen and counters stay in their original coordinates.
 # Adjacent room furniture is behind the robot, outside its working envelope.
 table(w,'dining_table',-2.0,.15,.58,.44,.76)
 for yy in [-.62,.91]:
  table(w,'dining_seat'+str(yy),-2.0,yy,.23,.22,.44)
  box(w,'chair_back'+str(yy),(-2,yy+(.2 if yy>0 else -.2),.75),(.23,.025,.28),'wood')
 if prep:
  box(w,'prep_board',(-.05,-.34,.812),(.23,.15,.012),'wood')
 # Original background kitchen geom materials have stable source names.
 records=json.loads((a.source/'scene_geometry.json').read_text())['objects']
 for i,obj in enumerate(records):
  g=w.find(f"geom[@name='scene_{i:04d}']")
  if g is not None and ('wood' in obj.get('material','') or 'oak' in obj.get('material','')):
   g.set('material','wood');g.attrib.pop('rgba',None)

names={'kitchen_dining':'Kitchen + dining','kitchen_prep':'Kitchen preparation counter','repair_workbench':'Repair / service workbench','packing_station':'Packing / inspection station','home_storage':'Home storage / assembly'}
for name in names:
 r,w=newbase(name.startswith('kitchen'))
 if name.startswith('kitchen'):kitchen(w,name=='kitchen_prep');campos=[-3.05,-3.5,2.45];target=[-1,.1,1.1];taskpos=[-1.4,-1.5,1.95];tasktarget=[-.12,0,1.0]
 else:
  if name=='home_storage':home(w)
  else:workbench(w,name=='packing_station')
  campos=[2.5,-3.1,2.3];target=[-.1,.55,1.0];taskpos=[1.45,-1.8,1.85];tasktarget=[0,0,.95]
 camera(w,'overview',campos,target,50 if name=='packing_station' else 46);camera(w,'task_camera',taskpos,tasktarget,53);camera(w,'side_camera',[-1.8,-1.6,1.8],[0,0,1.0],55)
 
 if name=='packing_station':camera(w,'material_detail',[.95,-.65,1.55],[.45,.60,.95],52)
 prune(r);E.indent(r);E.ElementTree(r).write(out/(name+'.xml'),encoding='unicode')
(out/'layouts.json').write_text(json.dumps(names,indent=2));
if Path(__file__).resolve() != (out/'build.py').resolve():shutil.copy2(__file__,out/'build.py')
print(out)

# Reapply the selected appearance after rebuilding baseline geometry.
import subprocess,sys
subprocess.run([sys.executable,str(out/"apply_materials.py"),str(out)],check=True)

subprocess.run([sys.executable,str(out/"apply_kitchen.py"),str(out)],check=True)
