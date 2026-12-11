from pathlib import Path
from robosuite.models.objects import MujocoXMLObject
class Prop(MujocoXMLObject):
 def __init__(self,kind,name,fixed=False,asset_root=None):
  super().__init__(str((Path(asset_root) if asset_root else Path(__file__).parent)/(kind+'.xml')),name=name,joints=None if fixed else 'default',obj_type='all',duplicate_collision_geoms=True)
