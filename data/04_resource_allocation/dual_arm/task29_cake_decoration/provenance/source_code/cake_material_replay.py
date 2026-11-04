"""Standalone recorded-state replay for the approved kinematic cake task.

Requires only the listed Python dependencies and package-local data/assets.
No robosuite installation or repository checkout is needed for replay.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse,hashlib,json,time
import h5py,mujoco,numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import trimesh


def density(p):
    grid=.0018;origin=p.min(axis=0)-.008
    shape=np.ceil((p.max(axis=0)-origin+.008)/grid).astype(int)+1
    field=np.zeros(shape,dtype='float32');coords=(p-origin)/grid;ij=np.floor(coords).astype(int);frac=coords-ij
    for x in (0,1):
        for y in (0,1):
            for z in (0,1):
                weight=np.prod(np.where([x,y,z],frac,1-frac),axis=1)
                np.add.at(field,tuple((ij+[x,y,z]).T),weight)
    field=gaussian_filter(field,1.20);voxels=min(field.size-1,max(4,round(len(p)*.05e-6/grid**3)))
    level=float(np.partition(field.ravel(),field.size-voxels)[field.size-voxels])
    return field,max(level,float(field.max())*.02),origin,grid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


class SceneReplay:
    def __init__(self,scene,width=1280,height=800):
        scene=Path(scene);root=ET.parse(scene).getroot()
        for node in root.iter():
            if 'file' in node.attrib:node.set('file',str((scene.parent/node.get('file')).resolve()))
        for light,color in zip(root.iter('light'),('.12 .13 .14','.58 .56 .52','.23 .25 .27')):
            light.set('diffuse',color);light.set('specular','.08 .08 .08')
        ET.SubElement(root.find('worldbody'),'light',name='food_soft_fill',pos='-.35 -.50 1.25',dir='.35 .42 -.28',diffuse='.20 .18 .15',specular='.025 .025 .025',castshadow='false')
        head=root.find('visual/headlight')
        if head is None:head=ET.SubElement(root.find('visual'),'headlight')
        head.set('ambient','.18 .18 .18');head.set('diffuse','.30 .30 .30');head.set('specular','.04 .04 .04')
        reserve=trimesh.creation.icosphere(subdivisions=6,radius=.001)
        node=root.find("./asset/mesh[@name='cream_surface']")
        fmt=lambda a:' '.join(f'{x:.8g}' for x in np.asarray(a).ravel())
        node.set('vertex',fmt(reserve.vertices));node.set('face',fmt(reserve.faces))
        self.m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));self.d=mujoco.MjData(self.m)
        self.renderer=mujoco.Renderer(self.m,width=width,height=height)
        self.opt=mujoco.MjvOption();self.opt.geomgroup[0]=0;self.opt.sitegroup[:]=0
        self.mesh=self.m.mesh('cream_surface').id;self.geom=self.m.geom('cream_surface_geom').id
        self.m.geom_pos[self.geom]=0;self.m.geom_quat[self.geom]=[1,0,0,0]
        self.m.mesh_pos[self.mesh]=0;self.m.mesh_quat[self.mesh]=[1,0,0,0];self.m.geom_rbound[self.geom]=2.

    def surface(self,p):
        if len(p)<4:self.m.geom_rgba[self.geom,3]=0;return
        self.m.geom_rgba[self.geom,3]=1
        field,level,origin,grid=density(p)
        v,f,n,_=marching_cubes(field,level,spacing=(grid,grid,grid),allow_degenerate=False)
        f=f[:,::-1].copy();fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        if np.sum(fn*n[f[:,0]])<0:n=-n
        v+=origin;m=self.m;mid=self.mesh
        va,vc=m.mesh_vertadr[mid],m.mesh_vertnum[mid];fa,fc=m.mesh_faceadr[mid],m.mesh_facenum[mid];na,nc=m.mesh_normaladr[mid],m.mesh_normalnum[mid]
        assert len(v)<=vc and len(f)<=fc and len(n)<=nc
        m.mesh_vert[va:va+vc]=v[0];m.mesh_vert[va:va+len(v)]=v
        m.mesh_normal[na:na+nc]=[0,0,1];m.mesh_normal[na:na+len(n)]=n
        m.mesh_face[fa:fa+fc]=0;m.mesh_face[fa:fa+len(f)]=f
        m.mesh_facenormal[fa:fa+fc]=0;m.mesh_facenormal[fa:fa+len(f)]=f
        self.renderer._gl_context.make_current();mujoco.mjr_uploadMesh(m,self.renderer._mjr_context,mid)

    def restore(self,qpos,positions,quaternions,stock,names,particles):
        self.d.qpos[:]=qpos
        for j,name in enumerate(names):
            i=self.m.body(name).mocapid[0];self.d.mocap_pos[i]=positions[j];self.d.mocap_quat[i]=quaternions[j]
        g=self.m.geom('reservoir_cream').id;h=stock*1e-6/(np.pi*.02**2)
        self.m.geom_size[g,1]=max(.0001,h/2);self.m.geom_pos[g,2]=.035+h/2
        mujoco.mj_kinematics(self.m,self.d);mujoco.mj_camlight(self.m,self.d);self.surface(particles)

    def frame(self):
        self.renderer.update_scene(self.d,camera='overview',scene_option=self.opt);return self.renderer.render().copy()

    def close(self):self.renderer.close()


def restore_control(m,d,g,k,names):
    state=g['states'][k];d.time=state[0];d.qpos[:]=state[1:1+m.nq];d.qvel[:]=state[1+m.nq:1+m.nq+m.nv]
    for j,name in enumerate(names):
        i=m.body(name).mocapid[0];d.mocap_pos[i]=g['mocap_positions'][k,j];d.mocap_quat[i]=g['mocap_quaternions'][k,j]
    mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)


def render_saved(v,g,k,names):
    c=int(g['video_state_indices'][k]);p=g['particle_positions'][k,:int(g['particle_counts'][k])]
    v.restore(g['states'][c,1:1+v.m.nq],g['mocap_positions'][c],g['mocap_quaternions'][c],g['cream_stock_ml'][c],names,p)
    return v.frame()


def check(root,verify=True):
    from PIL import Image
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text());reports=[]
    if verify:
        checks=json.loads((root/'checksums.json').read_text())['files']
        for path,digest in checks.items():assert sha(root/path)==digest,path
    with h5py.File(root/manifest['dataset'],'r') as h:
        for entry in manifest['episodes']:
            g=h['data'][entry['demo_id']];names=json.loads(g.attrs['object_names']);m=mujoco.MjModel.from_xml_path(str(root/entry['scene']));d=mujoco.MjData(m)
            maxerr=0.
            # Restore every control state and independently recover end-effector poses.
            states=g['states'][:];pos=g['mocap_positions'][:];quat=g['mocap_quaternions'][:];expected=g['eef_positions'][:]
            ids=[m.body(n).mocapid[0] for n in names];sites=[m.site(f'gripper{a}_right_grip_site').id for a in (0,1)]
            for k,state in enumerate(states):
                d.qpos[:]=state[1:1+m.nq];d.mocap_pos[ids]=pos[k];d.mocap_quat[ids]=quat[k];mujoco.mj_kinematics(m,d)
                maxerr=max(maxerr,float(np.max(abs(d.site_xpos[sites]-expected[k]))))
            assert maxerr<1e-9
            assert np.array_equal(g['actions'][:],states[1:,1:1+m.nq])
            v=SceneReplay(root/entry['scene']);rgb=[]
            for ref in entry['replay_references']:
                frame=render_saved(v,g,ref['frame'],names);target=np.array(Image.open(root/ref['image']).convert('RGB'))
                mae=float(np.mean(abs(frame.astype(float)-target)));assert mae<.25,(entry['demo_id'],ref['frame'],mae);rgb.append(mae)
            v.close();reports.append(dict(demo_id=entry['demo_id'],all_states_restored=len(states),eef_max_error_m=maxerr,rgb_mae=rgb,pass_=True));print('REPLAY',entry['demo_id'],len(states),maxerr,rgb,flush=True)
    return dict(pass_=True,replay_mode='saved kinematic rigid and deformable states',episodes=reports)


def main():
    root=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('--list',action='store_true');p.add_argument('--check',action='store_true');p.add_argument('--demo',type=int,default=1);p.add_argument('--speed',type=float,default=1);a=p.parse_args()
    if a.check:print(json.dumps(check(root),indent=2));return
    manifest=json.loads((root/'manifest.json').read_text())
    if a.list:
        for e in manifest['episodes']:print(e['demo_id'],e['video'],e['duration_s'])
        return
    assert a.speed>0
    import cv2
    entry=manifest['episodes'][a.demo-1]
    with h5py.File(root/manifest['dataset'],'r') as h:
        g=h['data'][entry['demo_id']];names=json.loads(g.attrs['object_names']);v=SceneReplay(root/entry['scene']);deadline=time.monotonic()
        try:
            for k in range(len(g['video_state_indices'])):
                frame=render_saved(v,g,k,names);cv2.imshow(entry['demo_id'],cv2.cvtColor(frame,cv2.COLOR_RGB2BGR));deadline+=1/(15*a.speed)
                if cv2.waitKey(max(1,round((deadline-time.monotonic())*1000)))&255==27:break
        finally:v.close();cv2.destroyAllWindows()

if __name__=='__main__':main()
