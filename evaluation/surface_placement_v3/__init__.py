"""Five reviewed placement amendments; preserve native task logic and old profiles."""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from types import MethodType
import numpy as np
from scipy.spatial import ConvexHull
from evaluation.supported_placement_v2 import placement_rules_v2 as support

PROFILE = 'surface_placement_v3'
TASKS = ('boba_tea_allocation', 'burger_allocation', 'lunchbox_cleanup', 'pizza_allocation', 'connector_recovery')
INSTRUCTIONS = json.loads(Path(__file__).with_name('instructions.json').read_text())


def body(e, name):
    for key in ('ids', 'body_ids'):
        ids = getattr(e, key, {})
        if name in ids:
            return int(ids[name])
    return support.object_body(e, getattr(e, name))


def supported_on(e, name, target, floor=None):
    """Physical support and COM over the surface, with 1 mm numerical allowance.

    No point target, orientation, velocity or timed hold is introduced here.
    Native release/upright/history checks remain separate.
    """
    m, d = support.models(e)
    bid, target_bid = body(e, name), body(e, target)
    gids = {support.geom_id(e, floor)} if floor else support.geoms(e, target_bid)
    if not support.contact(e, support.geoms(e, bid), gids, support=True):
        return False
    if floor:
        inside = support.over_surface(e, d.xipos[bid, :2], next(iter(gids)), margin=-.001)
    else:
        hull = ConvexHull(np.concatenate([support.points(e, g)[:, :2] for g in gids]))
        inside = np.all(hull.equations[:, :2] @ d.xipos[bid, :2] + hull.equations[:, 2] <= .001)
    return bool(inside and d.xipos[bid, 2] > d.xpos[target_bid, 2])


def rewrite(bound, old, new, extra=None):
    """Replace exactly one known predicate; fail closed if native source changes."""
    fn = bound.__func__
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    wanted = ast.dump(ast.parse(old, mode='eval').body)
    replacement = ast.parse(new, mode='eval').body
    class Replace(ast.NodeTransformer):
        count = 0
        def visit(self, node):
            if isinstance(node, ast.expr) and ast.dump(node) == wanted:
                self.count += 1
                return ast.copy_location(copy.deepcopy(replacement), node)
            return super().visit(node)
    transform = Replace()
    tree = transform.visit(tree)
    if transform.count != 1:
        raise RuntimeError(f'{fn.__qualname__}: expected one reviewed predicate, found {transform.count}')
    ast.fix_missing_locations(tree)
    namespace = dict(fn.__globals__, _surface_supported=supported_on)
    namespace.update(extra or {})
    exec(compile(tree, '<surface-placement-v3>', 'exec'), namespace)
    return MethodType(namespace[fn.__name__], bound.__self__)


def refresh_history(e):
    """Enhanced XML loading restores a new history after initial configuration."""
    if getattr(e.history, '_surface_placement_bound', False):
        return
    e.history.status = rewrite(e.history.status,
        "np.linalg.norm(self.e.pose('sponge')[0][:2]-SPONGE[:2])<.040",
        "_surface_supported(self.e, 'sponge', 'sponge_tray')")
    e.history._surface_placement_bound = True


def apply(e, task):
    if task not in TASKS:
        raise ValueError('No surface placement amendment for '+task)
    if hasattr(e, 'evaluation_scoring_profile'):
        raise ValueError('Configure a fresh environment only')
    if task == 'connector_recovery':
        # Preserve the earlier pillar-repair staging change and history wrapper.
        support.apply(e, task=task, profile='supported_placement_v2')
    else:
        m, _ = support.models(e)
        e._placement_geom_cache = {}
        e._placement_gripper_geoms = frozenset(g for g in range(m.ngeom)
            if (m.geom(g).name or '').startswith('gripper') and (m.geom_contype[g] or m.geom_conaffinity[g]))
    if task == 'boba_tea_allocation':
        e.measurements = rewrite(e.measurements,
            'np.linalg.norm(p[:2]-mat[:2])<.023 and abs(p[2]-mat[2]-.004)<.009',
            "_surface_supported(self, name, 'mat'+str(i), 'mat'+str(i)+'_base')")
    elif task == 'burger_allocation':
        old = 'np.linalg.norm(bp[:2]-pp[:2])<.025'
        new = "_surface_supported(self, bottom, f'plate{i}', f'plate{i}_floor')"
        native = next(cls.__dict__['evaluator_status'] for cls in type(e).__mro__
            if 'evaluator_status' in cls.__dict__ and 'bp[:2]-pp[:2]' in inspect.getsource(cls.__dict__['evaluator_status']))
        revised = rewrite(MethodType(native, e), old, new)
        if e.evaluator_status.__func__ is native:
            e.evaluator_status = revised
        else:
            # Preserve the precut-task subclass's metadata and variant labels.
            e.evaluator_status = rewrite(e.evaluator_status, 'super().evaluator_status()',
                '_surface_burger_status()', {'_surface_burger_status': revised})
    elif task == 'lunchbox_cleanup':
        refresh_history(e)
        e.evaluation_after_restore = lambda: refresh_history(e)
    elif task == 'pizza_allocation':
        e.status = rewrite(e.status, 'self.pose(n)[1][2,2]>.9',
            "n == 'brush' or self.pose(n)[1][2,2]>.9")
    else:
        # Read the native function: the v2 diagnostic wrapper is not its source.
        e.status = rewrite(MethodType(type(e).status, e),
            "np.linalg.norm(self.pose('connector')[0][:2]-self.sim.data.body_xpos[self.ids['discard']][:2])<.05",
            "_surface_supported(self, 'connector', 'discard', 'discard_floor') and not self._check_grasp(self.robots[0].gripper, self.connector.contact_geoms)")
    e.evaluation_scoring_profile = PROFILE
    e.evaluation_scoring_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    e.evaluation_instruction = INSTRUCTIONS[task]
    if isinstance(getattr(e, 'instruction', None), str):
        e.instruction = INSTRUCTIONS[task]
    return e
