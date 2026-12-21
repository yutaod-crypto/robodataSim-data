"""Marble appearance and independent removable cutting boards; run after base build."""
from pathlib import Path
import sys,json,copy,xml.etree.ElementTree as E
import numpy as np
p=Path(sys.argv[1]).resolve();records=json.loads((p/'seed/scene_geometry.json').read_text())['objects']
cfg=json.loads((p/'kitchen_options.json').read_text())
def vec(x):return ' '.join(f'{v:.8g}' for v in x)
def uv_mesh(src,dst):
 lines=src.read_text().splitlines();verts=[list(map(float,x.split()[1:4])) for x in lines if x.startswith('v ')]
 # One marble image spans 1.5 m; continuous world-XY grain across adjoining slabs.
 output=[x for x in lines if x.startswith(('v ','vn ','#'))]
 output += [f'vt {(v[0]+.6)/1.5:.8f} {(v[1]+.6)/1.5:.8f}' for v in verts]
 for line in lines:
  if line.startswith('f '):
   ids=[x.split('/')[0] for x in line.split()[1:]];output.append('f '+' '.join(f'{i}/{i}' for i in ids))
 dst.write_text('\n'.join(output)+'\n')
for name in ['kitchen_dining','kitchen_prep']:
 r=E.parse(p/(name+'.xml'));root=r.getroot();world=root.find('worldbody');asset=root.find('asset')
 E.SubElement(asset,'texture',{'name':'marble_surface','type':'2d','file':'assets/marble/marble_color.png'})
 E.SubElement(asset,'material',{'name':'counter_marble','texture':'marble_surface','rgba':'.93 .93 .93 1','texrepeat':'1 1','specular':'.32','shininess':'.32'})
 E.SubElement(asset,'texture',{'name':'board_wood_tex','type':'2d','file':'assets/derived/wood.png'})
 E.SubElement(asset,'material',{'name':'board_wood','texture':'board_wood_tex','texuniform':'false','rgba':'1 1 1 1','specular':'.10','shininess':'.12'})
 (p/'assets/kitchen-mapped').mkdir(exist_ok=True)
 for i,obj in enumerate(records):
  if 'counter' in obj['name'].lower() or obj['name']=='table_visual':
   g=world.find(f"geom[@name='scene_{i:04d}']")
   if g is None:continue
   mesh=asset.find(f"mesh[@name='{g.get('mesh')}']");dest=p/'assets/kitchen-mapped'/f'marble_{i:04d}.obj';uv_mesh(p/mesh.get('file'),dest);mesh.set('file',str(dest.relative_to(p)))
   g.set('material','counter_marble');g.attrib.pop('rgba',None)
 boards=[]
 # Existing pale decorative board: move BOTH visual and collision into free body.
 g=world.find("geom[@name='scene_0363']");c=world.find("geom[@name='scene_0363_coll']")
 if g is not None and c is not None:
  center=np.array(list(map(float,c.get('pos').split())));size=np.array(list(map(float,c.get('size').split())))
  world.remove(g);world.remove(c)
  b=E.SubElement(world,'body',{'name':'side_cutting_board','pos':vec(center)});E.SubElement(b,'freejoint',{'name':'side_cutting_board_free'})
  mesh=asset.find(f"mesh[@name='{g.get('mesh')}']");dest=p/'assets/kitchen-mapped/board_0363.obj';uv_mesh(p/mesh.get('file'),dest);mesh.set('file',str(dest.relative_to(p)))
  g.set('pos',vec(-center));g.set('material','board_wood');g.attrib.pop('rgba',None);b.append(g)
  c.set('pos','0 0 0');c.set('mass',str(float(np.prod(size*2)*cfg['board_density_kg_m3'])));b.append(c);boards.append(b)
 g=world.find("geom[@name='prep_board']")
 if g is not None:
  center=g.attrib.pop('pos');world.remove(g);b=E.SubElement(world,'body',{'name':'prep_cutting_board','pos':center});E.SubElement(b,'freejoint',{'name':'prep_cutting_board_free'})
  size=np.array(list(map(float,g.get('size').split())));g.set('mass',str(float(np.prod(size*2)*cfg['board_density_kg_m3'])));g.set('material','board_wood');g.set('friction','.7 .005 .0001');b.append(g);boards.append(b)
 root.find('visual/map').set('shadowclip','.8');root.find('visual/map').set('zfar','10');root.find('visual/quality').set('shadowsize','8192')
 E.SubElement(root,'statistic',{'center':'-1 0 1','extent':'5'})
 # Close-up camera for material and board review.
 pos=np.array([-1.4,-1.8,1.6]);target=np.array([-.05,-.3,.80]);z=pos-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
 E.SubElement(world,'camera',{'name':'counter_detail','pos':vec(pos),'xyaxes':vec(np.r_[x,y]),'fovy':'49'})
 if not cfg['include_cutting_boards']:
  for b in boards:world.remove(b)
 E.indent(root);r.write(p/(name+'.xml'),encoding='unicode')
 # A true scene without boards, not a render-only hide switch.
 clean=copy.deepcopy(root);cw=clean.find('worldbody')
 for b in list(cw.findall('body')):
  if b.get('name') in ['side_cutting_board','prep_cutting_board']:cw.remove(b)
 E.indent(clean);E.ElementTree(clean).write(p/(name+'_without_boards.xml'),encoding='unicode')
print('Marble worktops and removable boards built')
