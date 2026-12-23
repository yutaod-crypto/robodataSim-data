"""Load the review reset for a workshop task. Run without arguments to smoke-test all eight."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = sorted(f.parent.name for f in ROOT.glob('*/scene.xml'))

def load(name):
    if name not in TASKS:
        raise ValueError(f'Choose one of {TASKS}')
    folder = ROOT / name
    xml = folder / 'scene.xml'
    for el in ET.parse(xml).iter():
        filename = el.get('file')
        if filename:
            asset = (folder / filename).resolve()
            assert not Path(filename).is_absolute() and asset.is_relative_to(ROOT.parent) and asset.is_file(), filename
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    state = json.loads((folder / 'initial.json').read_text())
    data.qpos[:] = state['qpos']
    data.qvel[:] = state['qvel']
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    return model, data, options

if __name__ == '__main__':
    for task in sys.argv[1:] or TASKS:
        model, data, options = load(task)
        assert model.mesh('lathe_spindle').id >= 0
        for _ in range(10):
            mj.mj_step(model, data)
        assert np.isfinite(data.qpos).all() and not data.warning.number.any()
        print(task, 'OK')
