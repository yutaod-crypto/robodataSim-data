"""Render camera-only portable revisions from exported saved states, with no steps."""
import argparse
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--part', type=int, default=0)
    parser.add_argument('--parts', type=int, default=1)
    args = parser.parse_args()
    if not args.probe:
        root = args.job.resolve()
        completed = root/f'part_{args.part}.json'
        lock = root/f'part_{args.part}.lock'
        while True:
            if completed.exists():
                return
            try:
                with lock.open('x') as stream:
                    stream.write(str(os.getpid()))
                atexit.register(lambda: lock.unlink(missing_ok=True))
                break
            except FileExistsError:
                time.sleep(2)
    if args.runtime:
        sys.path.insert(0, str(args.runtime))
    os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl')
    import mujoco
    import numpy as np
    import imageio_ffmpeg
    from OpenGL import GL
    from mujoco import gl_context

    root = args.job.resolve()
    job = json.loads((root/'job.json').read_text())
    z = dict(np.load(root/'trace.npz'))
    states = z['states']
    indices = z['indices']
    model = mujoco.MjModel.from_xml_path(str(root/('render_scene.xml' if job.get('visual_adapter')=='cake' else 'scene.xml')))
    data = mujoco.MjData(model)
    grain_ids = None
    water = None
    portion_display = None
    recovery_visual = None
    cleaning_surface = None
    if job.get('visual_adapter') in ('recovery_jam','recovery_cleaning'):
        sys.path.insert(0,str(root))
        if job['visual_adapter']=='recovery_jam':
            from jam_breakfast_visual import JamVisual
            recovery_visual=JamVisual(model,z['parcels'].shape[1])
        else:
            from native_surface_visual import apply_surface
            cleaning_surface=apply_surface
    cake = job.get('visual_adapter') == 'cake'
    if cake:
        mesh_keys = json.loads((root/'mesh_keys.json').read_text())
        mesh_id=model.mesh('cream_surface').id
        cream_id=model.geom('cream_surface_geom').id
        model.geom_pos[cream_id]=0;model.geom_quat[cream_id]=[1,0,0,0]
        model.mesh_pos[mesh_id]=0;model.mesh_quat[mesh_id]=[1,0,0,0];model.geom_rbound[cream_id]=2.
        mocap_ids=[model.body(name).mocapid[0] for name in job['object_names']]
        previous_mesh=None
    if job.get('visual_adapter') == 'plant':
        for gid in range(model.ngeom):
            name = model.geom(gid).name or ''
            if name.startswith('soil_cup_') and not any(v in name for v in ('handle','grip_pad')):
                model.geom_rgba[gid] = [.32,.70,.78,.12 if 'lid' in name or 'roof' in name else .20]
        grain_ids = np.array([model.geom(f'grain_vis_{i}').id for i in range(5600)])
    if job.get('visual_adapter') == 'water':
        sys.path.insert(0, str(root))
        from water_visual import WaterVisual
        water = WaterVisual(root)
    if job.get('visual_adapter') == 'portion_scale':
        sys.path.insert(0, str(root))
        from portion_scale_visual import apply as portion_display
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 720
    if job['task'].startswith('30.'):
        # Retain the approved high-quality video renderer's runtime settings.
        model.vis.quality.offsamples = 4
        model.vis.quality.shadowsize = 4096
    if job.get('render_quality'):
        model.vis.quality.offsamples=job['render_quality']['msaa_samples']
        model.vis.quality.shadowsize=job['render_quality']['shadowmap_size']
    context = gl_context.GLContext(960, 720)
    context.make_current()
    mjr = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, mjr)
    scene = mujoco.MjvScene(model, maxgeom=40000)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    option.sitegroup[:] = 0
    # These task regions are authored as visible group-0 sites in the source.
    if job['task'].startswith('13.') or job['task'] == 'buffer_rearrangement':
        option.sitegroup[0] = 1
    if grain_ids is not None:
        option.geomgroup[:] = 0
        option.geomgroup[1] = 1
    backend = GL.glGetString(GL.GL_RENDERER).decode()
    print('BACKEND', backend, flush=True)
    width, height = job['resolution']
    panels = job['panels']
    start = len(indices)*args.part//args.parts
    end = len(indices)*(args.part+1)//args.parts
    selected = sorted({0, len(indices)//4, len(indices)//2, 3*len(indices)//4, len(indices)-1})
    sequence = selected if args.probe else range(start, end)
    encoder = None
    policy_encoder = None
    camera_streams = {}
    if not args.probe:
        command=[imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(job['fps']),
            '-i', 'pipe:0']
        encoding=['-an','-c:v','libx264','-threads','1','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart']
        if job.get('export_camera_streams'):
            labels=''.join(f'[c{i}]' for i in range(len(panels)))
            filters=[f'[0:v]split={len(panels)+1}[full]{labels}']
            for i,(name,(x,y,w,h)) in enumerate(panels.items()):
                chain=f'[c{i}]crop={w}:{h}:{x}:{y}'
                if (w,h)!=(480,360):chain+=',scale=480:360:flags=area'
                filters.append(chain+f'[v{i}]')
            command+=['-filter_complex_threads','1','-filter_complex',';'.join(filters),'-map','[full]']
        combined_encoding=encoding
        if job.get('combined_encoder')=='h264_nvenc':
            combined_encoding=['-an','-c:v','h264_nvenc','-preset','p7','-tune','hq',
                '-rc','constqp','-qp','16','-pix_fmt','yuv420p','-movflags','+faststart']
        command+=combined_encoding+[str(root/f'part_{args.part}.mp4')]
        if job.get('export_camera_streams'):
            for i,name in enumerate(panels):
                filename=f'stream_{name}_part_{args.part}.mp4'
                command+=['-map',f'[v{i}]']+encoding+[str(root/filename)]
                camera_streams[name]=dict(path=filename,resolution=[480,360],fps=job['fps'],
                    source_panel=panels[name],central_resampling='area 960x720 to 480x360' if panels[name][2:]==[960,720] else None)
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        if job.get('export_policy_camera'):
            policy = job['export_policy_camera'];pw,ph=policy['resolution']
            policy_encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
                '-f','rawvideo','-pix_fmt','rgb24','-s',f'{pw}x{ph}','-r',str(job['fps']),'-i','pipe:0',
                '-an','-c:v','libx264','-threads','1','-preset','fast','-crf','18','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(root/f'policy_part_{args.part}.mp4')],stdin=subprocess.PIPE)
    camera_positions = {name: [] for name in panels}
    minimum_variance = {name: 1e30 for name in panels}
    t0 = time.monotonic()
    try:
        for count, frame_index in enumerate(sequence):
            k = int(indices[frame_index])
            state = states[k]
            assert len(state) == 1+model.nq+model.nv+model.na
            data.time = state[0]
            data.qpos[:] = state[1:1+model.nq]
            data.qvel[:] = state[1+model.nq:1+model.nq+model.nv]
            if model.na:
                data.act[:] = state[1+model.nq+model.nv:]
            if 'eq_active' in z:
                data.eq_active[:] = z['eq_active'][k]
                model.eq_data[:] = z['eq_data'][k]
            if cake:
                data.mocap_pos[mocap_ids]=z['mocap_positions'][k]
                data.mocap_quat[mocap_ids]=z['mocap_quaternions'][k]
                gid=model.geom('reservoir_cream').id
                level=z['cream_stock_ml'][k]*1e-6/(np.pi*.02**2)
                model.geom_size[gid,1]=max(.0001,level/2);model.geom_pos[gid,2]=.035+level/2
                key=mesh_keys[frame_index]
                if key!=previous_mesh:
                    surface=np.load(root/'meshes'/(key+'.npz'))
                    v,f,n=surface['vertices'],surface['faces'],surface['normals']
                    model.geom_rgba[cream_id,3]=1 if len(v) else 0
                    if len(v):
                        va,vc=model.mesh_vertadr[mesh_id],model.mesh_vertnum[mesh_id]
                        fa,fc=model.mesh_faceadr[mesh_id],model.mesh_facenum[mesh_id]
                        na,nc=model.mesh_normaladr[mesh_id],model.mesh_normalnum[mesh_id]
                        assert len(v)<=vc and len(f)<=fc and len(n)<=nc
                        model.mesh_vert[va:va+vc]=v[0];model.mesh_vert[va:va+len(v)]=v
                        model.mesh_normal[na:na+nc]=[0,0,1];model.mesh_normal[na:na+len(n)]=n
                        model.mesh_face[fa:fa+fc]=0;model.mesh_face[fa:fa+len(f)]=f
                        model.mesh_facenormal[fa:fa+fc]=0;model.mesh_facenormal[fa:fa+len(f)]=f
                        mujoco.mjr_uploadMesh(model,mjr,mesh_id)
                    previous_mesh=key
            if recovery_visual is not None:
                recovery_visual.apply(z['material'][k],z['parcels'][k],z['parcel_owners'][k])
                recovery_visual.upload(mjr)
            if cleaning_surface is not None:
                cleaning_surface(model,z['surfaces'][k],z['tool_states'][k],mjr,z['resources'][k])
            mujoco.mj_forward(model, data)
            if job.get('notification'):
                notice=job['notification'];step=round(float(data.time)*job['fps'])
                first=round(notice['start_s']*job['fps']);last=first+round(notice['duration_s']*job['fps'])
                material=notice.get('before_material','waiting') if step<first else (notice['destination_privileged'] if step<last else notice.get('after_material','reminder'))
                model.geom_matid[model.geom('screen_pixels').id]=model.mat('mat_'+material).id
            if portion_display is not None:
                portion_display(model, *z['scale_display'][k])
            if grain_ids is not None:
                data.geom_xpos[grain_ids] = z['particle_positions'][k]
            frame = np.empty((height, width, 3), dtype=np.uint8)
            for name, (x, y, w, h) in panels.items():
                cid = model.camera(name).id
                camera.fixedcamid = cid
                mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL.value, scene)
                if water is not None:
                    from types import SimpleNamespace
                    water.add(SimpleNamespace(scene=scene), data, k if job.get('water_pre_action') else max(0,k-1))
                rect = mujoco.MjrRect(0, 0, w, h)
                mujoco.mjr_render(rect, scene, mjr)
                pixels = np.empty((h, w, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(pixels, None, rect, mjr)
                frame[y:y+h, x:x+w] = pixels[::-1]
                # Exact integer moment sums avoid a full-size float64 work
                # array. Every RGB pixel is retained and pixels are untouched.
                mean = float(pixels.sum(dtype=np.uint64)) / pixels.size
                second_moment = float(np.einsum('ijk,ijk->', pixels, pixels,
                    dtype=np.uint64, optimize=False)) / pixels.size
                minimum_variance[name] = min(minimum_variance[name], max(0.0, second_moment - mean * mean))
                if frame_index in selected:
                    camera_positions[name].append(data.cam_xpos[cid].tolist())
            if encoder:
                encoder.stdin.write(frame.tobytes())
            if policy_encoder:
                policy=job['export_policy_camera'];pw,ph=policy['resolution'];camera.fixedcamid=model.camera(policy['camera']).id
                mujoco.mjv_updateScene(model,data,option,None,camera,mujoco.mjtCatBit.mjCAT_ALL.value,scene)
                rect=mujoco.MjrRect(0,0,pw,ph);mujoco.mjr_render(rect,scene,mjr)
                pixels=np.empty((ph,pw,3),dtype=np.uint8);mujoco.mjr_readPixels(pixels,None,rect,mjr)
                policy_encoder.stdin.write(pixels[::-1].tobytes())
            if frame_index in selected:
                # Portable binary PPM avoids another runtime dependency.
                with (root/f'frame_{frame_index:06d}.ppm').open('wb') as stream:
                    stream.write(f'P6\n{width} {height}\n255\n'.encode())
                    stream.write(frame.tobytes())
            if count % 200 == 0:
                print('RENDER', job['task'], job['demo_id'], count, '/', len(sequence), round(time.monotonic()-t0, 1), flush=True)
    finally:
        mjr.free()
        context.free()
        if encoder:
            encoder.stdin.close()
            assert encoder.wait() == 0
        if policy_encoder:
            policy_encoder.stdin.close()
            assert policy_encoder.wait() == 0
    report = dict(backend=backend, mujoco=mujoco.__version__, frames=len(sequence), start=start, end=end,
        seconds=time.monotonic()-t0, fps=job['fps'], resolution=job['resolution'], panels=panels,
        camera_positions=camera_positions, minimum_panel_variance=minimum_variance,
        physics_steps=0, same_state_all_views=True, overlays=False)
    report['camera_streams']=camera_streams
    report['panel_variance_method']='all pixels; uint64 first and second moment sums'
    report['encoders']=dict(combined=job.get('combined_encoder','libx264'),camera_streams='libx264',
        combined_settings='p7 hq constqp16' if job.get('combined_encoder')=='h264_nvenc' else 'fast crf18',
        camera_stream_settings='fast crf18')
    report['render_quality'] = dict(msaa_samples=int(model.vis.quality.offsamples),shadowmap_size=int(model.vis.quality.shadowsize))
    (root/('probe.json' if args.probe else f'part_{args.part}.json')).write_text(json.dumps(report, indent=2))
    print('DONE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
