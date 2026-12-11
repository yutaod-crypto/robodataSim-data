from pathlib import Path
from robosuite.models.objects import MujocoXMLObject
ROOT=Path(__file__).resolve().parent
class Prop(MujocoXMLObject):
 def __init__(self,kind,name,fixed=True):
  super().__init__(str(ROOT/(kind+'.xml')),name=name,joints=None if fixed else 'default',obj_type='all',duplicate_collision_geoms=True)
