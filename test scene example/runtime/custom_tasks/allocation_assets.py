"""Small MJCF construction helpers shared by discrete allocation props."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
from robosuite.models.objects import MujocoXMLObject

def words(v):
    return ' '.join(f'{float(x):.8g}' for x in v)

class Asset:
    def __init__(self, name):
        self.root=E.Element('mujoco',model=name)
        E.SubElement(self.root,'compiler',angle='radian')
        self.assets=E.SubElement(self.root,'asset')
        outer=E.SubElement(E.SubElement(self.root,'worldbody'),'body')
        self.body=E.SubElement(outer,'body',name='object')
        for name,pos in [('bottom_site',[0,0,0]),('top_site',[0,0,.22]),('horizontal_radius_site',[.10,0,0])]:
            E.SubElement(outer,'site',name=name,pos=words(pos),size='.001',rgba='0 0 0 0')
        self.i=0
    def geom(self,kind,pos,size,color,name=None,collision=True,**kw):
        self.i+=1
        args=dict(name=name or f'g{self.i}',type=kind,pos=words(pos),size=words(size),rgba=words(color),group='0' if collision else '1',contype='1' if collision else '0',conaffinity='1' if collision else '0',density='450' if collision else '0',friction='1.2 .005 .0001',solref='.01 1')
        args.update({k:words(v) if isinstance(v,(list,tuple,np.ndarray)) else str(v) for k,v in kw.items()})
        return E.SubElement(self.body,'geom',**args)
    def ring(self,xy,radius,z,height,color,wall=.004,n=32,name='wall',collision=True):
        for j,a in enumerate(np.linspace(0,2*np.pi,n,endpoint=False)):
            self.geom('box',[xy[0]+radius*np.cos(a),xy[1]+radius*np.sin(a),z+height/2],[wall/2,radius*np.tan(np.pi/n)*1.025,height/2],color,name=f'{name}{j}',euler=[0,0,a],collision=collision)
    def save(self,path):
        E.indent(self.root);Path(path).write_text(E.tostring(self.root,encoding='unicode'))

class Prop(MujocoXMLObject):
    def __init__(self,root,kind,name,fixed=False):
        super().__init__(str(Path(root)/(kind+'.xml')),name=name,joints=None if fixed else 'default',obj_type='all',duplicate_collision_geoms=True)
