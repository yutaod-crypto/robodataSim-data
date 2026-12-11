from pathlib import Path
from robosuite.models.objects import MujocoXMLObject
ROOT=Path(__file__).resolve().parent
class Drawer(MujocoXMLObject):
 def __init__(self,i):super().__init__(str(ROOT/f'drawer_{i}.xml'),name=f'mapping_drawer{i}',joints=None,obj_type='all',duplicate_collision_geoms=True)
class Part(MujocoXMLObject):
 def __init__(self,i):super().__init__(str(ROOT/f'part_{i}.xml'),name=f'mapping_part{i}',obj_type='all',duplicate_collision_geoms=True)
class Shelf(MujocoXMLObject):
 def __init__(self):super().__init__(str(ROOT/'cabinet.xml'),name='mapping_shelf',joints=None,obj_type='all',duplicate_collision_geoms=True)
class Workmat(MujocoXMLObject):
 def __init__(self):super().__init__(str(ROOT/'workmat.xml'),name='mapping_workmat',joints=None,obj_type='all',duplicate_collision_geoms=True)
