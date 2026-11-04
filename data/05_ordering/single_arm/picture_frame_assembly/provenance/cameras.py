"""Three calibrated virtual RGB cameras; changes no joints or collision bodies."""
import xml.etree.ElementTree as ET
import numpy as np
DEFAULT_WRIST='robot0_eye_in_hand'
CAMERAS=(DEFAULT_WRIST,'wrist_lower','ego')
WIDTH,HEIGHT,FPS=480,360,20
RIG={
 'wrist_lower':{'parent':'robot0_right_hand','position':[-.085,0,.065],'target':[0,0,.23],'up':[1,0,0],'fovy':85},
 'ego':{'parent':'world','position':[-.76,-.6375,1.7875],'target':[-.04,0,1.00],'up':[0,0,1],'fovy':66},
}
def xyaxes(position,target,up):
 forward=np.asarray(target)-position;forward=forward/np.linalg.norm(forward)
 right=np.cross(forward,up);right/=np.linalg.norm(right)
 vertical=np.cross(right,forward)
 return np.r_[right,vertical]
def augment_xml(xml):
 root=ET.fromstring(xml)
 # Preserve the recorded default camera verbatim. Other source cameras remain
 # in the model but are not among the three exported observation streams.
 if root.find(f".//camera[@name='{DEFAULT_WRIST}']") is None:
  raise ValueError('Source model has no default wrist camera')
 for parent in root.iter():
  for child in list(parent):
   if child.tag=='camera' and child.get('name') in RIG:parent.remove(child)
 for name,spec in RIG.items():
  parent=root.find('worldbody') if spec['parent']=='world' else root.find(f".//body[@name='{spec['parent']}']")
  if parent is None:raise ValueError(spec['parent'])
  ET.SubElement(parent,'camera',name=name,pos=' '.join(map(str,spec['position'])),xyaxes=' '.join(map(str,xyaxes(spec['position'],spec['target'],spec['up']))),fovy=str(spec['fovy']))
 visual=root.find('visual')
 if visual is None:visual=ET.SubElement(root,'visual')
 glob=visual.find('global')
 if glob is None:glob=ET.SubElement(visual,'global')
 glob.set('offwidth',str(WIDTH));glob.set('offheight',str(HEIGHT))
 return ET.tostring(root,encoding='unicode')
def set_state(model,data,state):
 import mujoco
 assert len(state)==1+model.nq+model.nv+model.na
 data.time=state[0];data.qpos[:]=state[1:1+model.nq];data.qvel[:]=state[1+model.nq:1+model.nq+model.nv]
 if model.na:data.act[:]=state[-model.na:]
 mujoco.mj_forward(model,data)
def calibration(xml):
 root=ET.fromstring(xml)
 parent=next(b for b in root.iter() if b.find(f"camera[@name='{DEFAULT_WRIST}']") is not None)
 original=parent.find(f"camera[@name='{DEFAULT_WRIST}']")
 fovy=float(original.get('fovy','45'));f=HEIGHT/2/np.tan(np.deg2rad(fovy)/2)
 result={DEFAULT_WRIST:{'parent':parent.get('name','world'),'source_camera_unchanged':True,
  'source_attributes':dict(original.attrib),'position':list(map(float,original.get('pos','0 0 0').split())),
  'fovy':fovy,'resolution':[WIDTH,HEIGHT],'intrinsics':[[f,0,WIDTH/2],[0,f,HEIGHT/2],[0,0,1]],'distortion':[0,0,0,0,0]}}
 for name,spec in RIG.items():
  f=HEIGHT/2/np.tan(np.deg2rad(spec['fovy'])/2)
  result[name]={**spec,'resolution':[WIDTH,HEIGHT],'intrinsics':[[f,0,WIDTH/2],[0,f,HEIGHT/2],[0,0,1]],'distortion':[0,0,0,0,0],'xyaxes':xyaxes(spec['position'],spec['target'],spec['up']).tolist()}
 return result
