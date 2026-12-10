"""Load a published single-arm initial scene without training recordings.

This module restores physics state, not a Robosuite controller or task scorer.
The condition dictionary is evaluator-side context, not a policy observation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'splits/horizonlogic_20261203/single_arm_initial_states/manifest.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(root=ROOT):
    return json.loads((Path(root) / MANIFEST).read_text())


def contained(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or external file: {relative}')
    return path


def get_record(task, episode_index, root=ROOT):
    matches = [r for r in manifest(root)['episodes']
               if r['task'] == task and r['episode_index'] == episode_index]
    if len(matches) != 1:
        raise ValueError('Select a published test episode_index for this task; indices are zero-based.')
    return matches[0]


def resolved_xml(record, root=ROOT):
    """Resolve packaged asset paths for reset_from_xml_string callers."""
    root = Path(root).resolve()
    scene = contained(root, record['files']['scene'])
    xml = ET.parse(scene).getroot()
    assets = manifest(root)['assets']
    for element in xml.iter():
        filename = element.get('file')
        if filename is None:
            continue
        if Path(filename).is_absolute():
            raise ValueError('Scene contains an absolute asset reference')
        path = (scene.parent / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Scene asset is outside the downloaded package')
        relative = str(path.relative_to(root))
        if relative not in assets or digest(contained(root, relative)) != assets[relative]:
            raise ValueError(f'Missing or damaged asset: {relative}')
        element.set('file', str(path))
    return ET.tostring(xml, encoding='unicode')


def read_inputs(record, root=ROOT):
    for key, relative in record['files'].items():
        if digest(contained(root, relative)) != record['sha256'][key]:
            raise ValueError(f'Checksum mismatch: {relative}')
    with np.load(contained(root, record['files']['state']), allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    context = json.loads(contained(root, record['files']['condition']).read_text())
    return arrays, context


def apply_state(model, data, arrays):
    """Robosuite flattened state order is [time, qpos, qvel, act]."""
    state = arrays['state']
    if state.shape != (1 + model.nq + model.nv + model.na,) or not np.isfinite(state).all():
        raise ValueError('State/model dimension mismatch or nonfinite initial state')
    mujoco.mj_resetData(model, data)
    data.time = state[0]
    data.qpos[:] = state[1:1 + model.nq]
    data.qvel[:] = state[1 + model.nq:1 + model.nq + model.nv]
    if model.na:
        data.act[:] = state[-model.na:]
    if 'stain_alpha' in arrays:
        for i, alpha in enumerate(arrays['stain_alpha']):
            model.geom_rgba[model.geom('lunchbox_stain' + str(i)).id, 3] = alpha
    mujoco.mj_forward(model, data)


def load(task, episode_index, root=ROOT):
    """Return (model, data, condition, record) at the frozen physics start.

    Do not pass dataset OSC/joint-target actions directly to data.ctrl. For
    benchmark evaluation, use the matching task environment/controller and
    restore its semantic context as documented in SINGLE_ARM_INITIAL_STATES.md.
    """
    if mujoco.__version__ != '3.9.0':
        raise RuntimeError('Recorded-state compatibility requires mujoco==3.9.0')
    record = get_record(task, episode_index, root)
    arrays, condition = read_inputs(record, root)
    model = mujoco.MjModel.from_xml_string(resolved_xml(record, root))
    data = mujoco.MjData(model)
    apply_state(model, data, arrays)
    return model, data, condition, record


def verify(root=ROOT, render_dir=None):
    rows = []
    rendered_tasks = set()
    for record in manifest(root)['episodes']:
        model, data, _, _ = load(record['task'], record['episode_index'], root)
        arrays, _ = read_inputs(record, root)
        observed = np.concatenate(([data.time], data.qpos, data.qvel, data.act))
        np.testing.assert_array_equal(observed, arrays['state'])
        poses = json.loads(contained(root, record['files']['poses']).read_text())
        for body in poses['bodies']:
            i = model.body(body['name']).id
            np.testing.assert_allclose(data.xpos[i], body['position'], atol=1e-12, rtol=0)
            np.testing.assert_allclose(data.xquat[i], body['quaternion_wxyz'], atol=1e-12, rtol=0)
        for camera in record['cameras']:
            assert model.camera(camera).id >= 0, camera
        # Check repeatability after modifying the simulator, not just parsing files.
        data.qpos[:] += 0.001
        apply_state(model, data, arrays)
        np.testing.assert_array_equal(data.qpos, arrays['state'][1:1+model.nq])
        rendered = False
        if render_dir is not None and record['task'] not in rendered_tasks:
            render(model, data, record, Path(render_dir) / record['task'])
            rendered_tasks.add(record['task'])
            rendered = True
        rows.append({'task': record['task'], 'episode_index': record['episode_index'],
                     'state_exact': True, 'body_poses_match': True, 'reset_repeatable': True,
                     'three_cameras_present': True, 'three_cameras_rendered': rendered})
        print(record['task'], record['episode_index'], 'PASS', flush=True)
    return {'mujoco_version': mujoco.__version__, 'checks_passed': len(rows),
            'scope': 'initial-state restoration and asset/camera portability; not task success or policy rollouts',
            'rows': rows}


def render(model, data, record, destination):
    from PIL import Image
    destination.mkdir(parents=True, exist_ok=True)
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    with mujoco.Renderer(model, height=360, width=480) as renderer:
        for camera in record['cameras']:
            renderer.update_scene(data, camera=camera, scene_option=option)
            rgb = renderer.render()
            assert rgb.shape == (360, 480, 3) and rgb.std() > 0
            Image.fromarray(rgb).save(destination / (camera + '.png'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-all', action='store_true')
    parser.add_argument('--task')
    parser.add_argument('--episode', type=int)
    parser.add_argument('--render-dir', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.verify_all:
        result = verify(render_dir=args.render_dir)
        if args.report:
            args.report.write_text(json.dumps(result, indent=2) + '\n')
    else:
        if args.task is None or args.episode is None:
            parser.error('Supply --verify-all or both --task and --episode')
        model, data, context, record = load(args.task, args.episode)
        print(json.dumps({'task': args.task, 'episode_index': args.episode,
                          'nq': model.nq, 'nv': model.nv, 'cameras': record['cameras']}))
        if args.render_dir:
            render(model, data, record, args.render_dir)
