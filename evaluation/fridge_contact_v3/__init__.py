"""Fridge exterior placement revision. No reset, physics or policy changes."""
import hashlib
from pathlib import Path
from types import MethodType
import numpy as np

PROFILE = 'fridge_contact_v3'
GROCERIES = ('milk', 'juice', 'yogurt')
INSTRUCTION = (
    'Scene: an open refrigerator with a removable shelf, a sliding lower drawer, milk, juice and yogurt, '
    'an outside staging tray, a cleaning pad and a sponge. Observe and remember the original grocery and shelf locations. '
    'Stage all three groceries together on the outside tray before removing the shelf. Each grocery must contact the tray floor '
    'with its center of mass over that floor; no assigned spot, centering, heading or upright orientation is required during staging. '
    'Remove the empty shelf from the fridge; removal is recorded after its world X position decreases by more than 20 cm from its original position. '
    'Wipe its upper glass surface with the sponge until at least 80 percent is covered. '
    'Cleaning counts while the shelf touches the cleaning pad; no centering, flatness or orientation requirement applies on the pad. '
    'Return the shelf within 3 cm of its original location on its ledges, with its up axis within 11.5 degrees of world up '
    'and its local X axis within 16.3 degrees of world X. '
    'Return the sponge within 6 cm of its original location, in any orientation. '
    'Return each grocery upright within 15 degrees to its original shelf or drawer support and original region: '
    'within 4 cm in world X, 5 cm in world Y and 2.5 cm in height. Release the groceries, shelf, sponge and drawer. '
    'Close the sliding drawer to within 1.2 cm. The outer fridge door is not scored. There is no no-reinspection rule for this task.'
)


def staging_flags(history, pairs=None):
    """On the physical tray floor, without a decorative point or orientation gate."""
    e = history.e
    pairs = history.contacts() if pairs is None else pairs
    m, d = e.sim.model._model, e.sim.data._data
    floor = m.geom('tray_base').id
    center, rotation, half = d.geom_xpos[floor], d.geom_xmat[floor].reshape(3, 3), m.geom_size[floor]
    result = {}
    for name in GROCERIES:
        bid = getattr(e, name+'_id')
        local = rotation.T @ (d.xipos[bid] - center)
        result[name] = bool(history.touches(pairs, name+'_', 'tray_base') and
                            np.all(np.abs(local[:2]) <= half[:2] + .001) and local[2] >= 0)
    return result


def update(self):
    e = self.e
    self.steps += 1
    pairs = self.contacts()
    sp, sr = e.pose('shelf')
    current = staging_flags(self, pairs)
    self.staged = {n: self.staged[n] or current[n] for n in GROCERIES}
    if all(current.values()) and not self.all_staged:
        self.all_staged = True
        self.events.append(dict(event='all_groceries_staged', step=self.steps))
    if self.all_staged and sp[0] < self.shelf_target[0] - .20 and not self.shelf_removed:
        self.shelf_removed = True
        self.events.append(dict(event='shelf_removed', step=self.steps))
    onpad = self.touches(pairs, 'shelf_', 'cleaning_pad_')
    empty = not any(self.touches(pairs, n+'_', 'shelf_') for n in GROCERIES)
    sponge_contact = any((a.startswith(('sponge_foam', 'sponge_scrub')) and b.startswith('shelf_glass')) or
                         (b.startswith(('sponge_foam', 'sponge_scrub')) and a.startswith('shelf_glass')) for a,b in pairs)
    if self.all_staged and self.shelf_removed and onpad and empty and sponge_contact:
        sponge_pos, sponge_rot = e.pose('sponge')
        world = sp + np.column_stack((self.grid, np.full(len(self.grid), .006))) @ sr.T
        local = (world - sponge_pos) @ sponge_rot
        self.covered |= np.all(abs(local[:,:2]) < np.array([.032,.024]), axis=1) & (abs(local[:,2]) < .008)


def status(self):
    result = self._fridge_native_status()
    result['metric_version'] = PROFILE
    result['sponge_returned'] = bool(np.linalg.norm(self.e.pose('sponge')[0] - self.sponge_target) < .06)
    result['success'] = bool(self.all_staged and self.shelf_removed and result['cleaning_coverage'] >= .8 and
                             result['shelf_returned'] and result['sponge_returned'] and result['drawer_closed'] and
                             result['released'] and all(v['correct'] for v in result['items'].values()))
    return result


def apply(env):
    history = env.history
    if hasattr(history, '_fridge_native_status'):
        raise ValueError('Fridge profile already applied to this history')
    history._fridge_native_status = history.status
    history.update = MethodType(update, history)
    history.status = MethodType(status, history)
    env.evaluation_scoring_profile = PROFILE
    env.evaluation_scoring_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env.evaluation_instruction = INSTRUCTION
    return env
