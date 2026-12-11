from pathlib import Path
from robosuite.models.objects import MujocoXMLObject
ROOT=Path(__file__).resolve().parent
class Purse(MujocoXMLObject):
 def __init__(self,index):super().__init__(str(ROOT/f'purse_{index}.xml'),name=f'purse{index}',obj_type='all',duplicate_collision_geoms=True)
class Token(MujocoXMLObject):
 def __init__(self):super().__init__(str(ROOT/'token.xml'),name='memory_token',obj_type='all',duplicate_collision_geoms=True)
class Cabinet(MujocoXMLObject):
 def __init__(self):super().__init__(str(ROOT/'cabinet.xml'),name='memory_cabinet',joints=None,obj_type='all',duplicate_collision_geoms=True)
class Tray(MujocoXMLObject):
 def __init__(self):super().__init__(str(ROOT/'tray.xml'),name='retrieval_tray',joints=None,obj_type='all',duplicate_collision_geoms=True)
