"""Procedural oak finish and bevelled visual meshes; collisions remain analytic."""
from pathlib import Path
import itertools
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter
from PIL import Image
ROOT=Path(__file__).parent

def texture():
 rng=np.random.default_rng(35);h,w=512,1024
 y,x=np.mgrid[0:h,0:w];u=x/w;v=y/h
 warp=.010*np.sin(u*10+v*8)+.004*np.sin(u*25-v*5)
 grain=v+warp
 # Long oak fibres and subtle growth rings, without painted-on symbols.
 rings=np.sin(grain*190+1.1*np.sin(grain*31))
 pores=np.maximum(0,np.sin(grain*920+np.sin(u*16))-.82)
 cloudy=gaussian_filter(rng.normal(size=(h,w)),(18,70));cloudy/=cloudy.std()
 fine=gaussian_filter(rng.normal(size=(h,w)),(.45,4))
 tone=7*rings-30*pores+3*cloudy+2*fine
 # Small natural knot, elongated along the grain.
 radius=np.sqrt(((u-.70)/.12)**2+((v-.32)/.024)**2)
 tone+=np.exp(-radius*radius*.6)*(-17+7*np.sin(radius*13))
 rgb=np.array([163,119,74])[None,None,:]+tone[:,:,None]*np.array([1,.85,.60])
 Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(ROOT/'oak_grain.png')

def mesh(path,half,bevel,axis):
 half=np.array(half);r=min(bevel,float(min(half))*.6);points=[]
 for signs in itertools.product((-1,1),repeat=3):
  for a in np.linspace(0,np.pi/2,5):
   for b in np.linspace(0,np.pi/2,5):
    normal=np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
    points.append(np.array(signs)*(half-r+r*normal))
 points=np.unique(np.round(points,9),axis=0);hull=ConvexHull(points);cross=next(i for i in np.argsort(half)[::-1] if i!=axis)
 with path.open('w') as f:
  for p in points:f.write('v '+' '.join(map(str,p))+'\n')
  for p in points:f.write(f'vt {p[axis]/(2*half[axis])+.5:.7f} {p[cross]/(2*half[cross])+.5:.7f}\n')
  for face,eq in zip(hull.simplices,hull.equations):
   a,b,c=face
   if np.dot(np.cross(points[b]-points[a],points[c]-points[a]),eq[:3])<0:b,c=c,b
   f.write('f '+' '.join(f'{i+1}/{i+1}' for i in (a,b,c))+'\n')

def apply(path):
 tree=E.parse(path);root=tree.getroot();asset=root.find('asset')
 if asset is None:asset=E.SubElement(root,'asset')
 E.SubElement(asset,'texture',name='oaktex',type='2d',file='oak_grain.png')
 E.SubElement(asset,'material',name='oakfinish',texture='oaktex',texuniform='false',specular='.13',shininess='.17',rgba='1 1 1 1')
 for body in list(root.iter('body')):
  for g in list(body.findall('geom')):
   name=g.get('name');kind=g.get('type');size=list(map(float,g.get('size','1').split()))
   if name.startswith('seam'):
    body.remove(g);continue
   visual=E.SubElement(body,'geom',name=name+'_surface',pos=g.get('pos'),group='1',contype='0',conaffinity='0',mass='0')
   for orientation in ('quat','euler','axisangle'):
    if g.get(orientation):visual.set(orientation,g.get(orientation))
   iswood=name=='plank'
   if kind=='box' and iswood:
    meshname=path.stem+'_'+name.replace('-','m')+'_rounded';filename=meshname+'.obj'
    axis=2 if name.startswith('leg') else 1 if name=='crossbar' else 0
    mesh(ROOT/filename,size,.0016 if name!='front_rail' else .001,axis)
    E.SubElement(asset,'mesh',name=meshname,file=filename)
    visual.set('type','mesh');visual.set('mesh',meshname);visual.set('material','oakfinish')
    if name.startswith('foot'):visual.set('rgba','.85 .85 .85 1')
   else:
    visual.set('type',kind);visual.set('rgba',g.get('rgba'))
    if kind=='mesh':visual.set('mesh',g.get('mesh'))
    else:visual.set('size',g.get('size'))
   # Contact material and mass are unchanged; no duplicate visual collider.
 E.indent(root);tree.write(path)

if __name__=='__main__':
 texture()
 for kind in ('frame','seat'):apply(ROOT/f'{kind}.xml')
