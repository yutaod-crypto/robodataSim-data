from pathlib import Path
from robosuite.models.objects import MujocoXMLObject
ASSET_ROOT=Path(__file__).parent
class Prop(MujocoXMLObject):
 def __init__(self,kind,name,fixed=False):
  super().__init__(str(ASSET_ROOT/(kind+'.xml')),name=name,joints=None if fixed else 'default',obj_type='all',duplicate_collision_geoms=True)
