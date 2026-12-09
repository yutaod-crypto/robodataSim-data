"""Host-only, opt-in supported-placement scoring. Does not alter physics or resets.

Apply AFTER restoring a frozen initial state/context. Never apply to a live or
continued historical trial. The native task code remains the history authority.
"""
import hashlib
from pathlib import Path
from types import MethodType
import numpy as np
import mujoco
from scipy.spatial import ConvexHull

PROFILE = 'supported_placement_v2'
TASKS = frozenset(('table_setting', 'water_recovery', 'label_memory',
                  'mapping_memory', 'purse_memory', 'connector_recovery',
                  'bench_assembly', 'picture_frame_assembly'))
CONTACT_SLOP = .001
MAX_PENETRATION = .003
EDGE_MARGIN = .002
MAX_LINEAR_SPEED = .03
MAX_ANGULAR_SPEED = .3

# Public task requirements only: no episode-specific hidden state or solution.
INSTRUCTIONS = {
 'table_setting': 'Scene: a dining tabletop with a white plate, blue handled mug, silver spoon and green serving bowl. Place the plate on the woven placemat, the mug upright on the round coaster and the spoon flat on the linen napkin. The physical mat, coaster and napkin define the target regions; the decorative stitched outlines are not placement limits. Centering and spoon heading are not required; harmless rim or handle overhang is allowed. Objects must rest on their own target, with their center of mass safely over it, be released and settled. Keep vessels upright and flat items face up within 15 degrees. Leave any initially correct setting ungrasped and within 2 cm of its initial position. Only after all three settings are correct, put the serving bowl upright on the small trivet and release it. Disturbing an initially correct setting or placing the serving bowl early permanently fails the task. There is no required order among the first three settings.',
 'water_recovery': 'Scene: a water bottle, a target mat, a spare-cup station and possibly a tipped or upside-down cup. Right the existing cup; fetch the spare only when the primary cup is absent. Place the chosen cup upright within 10 degrees, released and settled with its center of mass over the physical mat and supported by it; exact centering is unnecessary. Recover the cup before pouring. Transfer at least 60 ml, spill no more than 10 ml, leave the filled cup supported on the mat and return the bottle upright. Fetching an unnecessary spare or pouring before recovery permanently fails the task.',
 'label_memory': 'Scene: two packages with underside colored labels, an operating pad, a scale and colored destination trays. Inspect both labels and remember their colors before concealing either label. Turn labels face down, release and stack both packages on the pad with stable support and overlap; exact centering is not required. Do not expose a concealed label again. Weigh one package at a time, with its footprint on the scale, then place it fully inside the tray matching its remembered color before weighing the next. Keep packages upright and released; the first tray chosen must be correct. Reinspection, premature concealment, skipping the stack, incorrect weighing order or a wrong first tray permanently fails the task.',
 'mapping_memory': 'Scene: two bread slices, two fillings, four drawers and an assembly board. Store each ingredient in its indicated drawer and remember the mapping. Release all ingredients and close all drawers to conceal the mapping. Retrieve without searching: open the correct drawer for the next ingredient, assemble one bread slice, both fillings in either order, then the other bread slice. Both bread slices are interchangeable. Open only the chosen drawer until its ingredient is placed; retrieve one ingredient at a time. Assemble anywhere on the board with each layer supported by the preceding layer, adequate overlap and a stable released stack. Layers must remain face up. Exact layer centering is unnecessary. Wrong first drawer choices, searching other drawers, multiple ingredients placed together or incorrect layer order permanently fails the task.',
 'purse_memory': 'Scene: three identifiable purses, a gold key fob, a cabinet with three assigned bays and a silver tray. Follow the initial target cue: put the fob in the indicated purse, with that purse open, and release it. Close all three purses, then move them to the cabinet bays shown by the destination assignment. Each purse must fit inside its bay, rest upright on the cabinet floor, settle and be released; no fixed horizontal heading or exact center is required. Keep the purses closed and the fob inside during rearrangement. Then open the remembered purse first, retrieve the fob and place it fully inside the silver tray, released. Opening a wrong purse first, opening purses during rearrangement or losing the fob during rearrangement fails the task.',
 'connector_recovery': 'Scene: a housing with two pillar modules, a bridge connector, a spare bridge, a discard tray and a hinged lid. Inspect the current condition. Leave correctly seated parts alone, repair misalignment and replace a damaged bridge with the spare. Before repairing a pillar obstructed by the bridge, extract the bridge and set it down released and settled on the table clear of the housing footprint, with at least 1 cm clearance. There is no fixed staging point. Seat both pillars correctly before reinstalling the bridge. Keep the socket alignment requirements. For a damaged bridge, put the removed bridge in its discard tray. Close the lid only after both pillars and the correct bridge are seated. Closing early or violating the required pillar-repair sequence permanently fails the task.',
 'bench_assembly': 'Scene: a tabletop, two leg frames, assembly supports and a green destination region. Turn the tabletop over to expose its underside clips. Install and release both leg frames into their matching sockets while the underside is exposed. Keep both frames correctly connected while turning the assembled bench upright. Place it with all four foot footprints inside the marked green region, supported by the table, settled and fully released. The tabletop need not be centered on one target point. Turning over before both frames are installed, or losing a connection at turnover, permanently fails the task.',
 'picture_frame_assembly': 'Scene: a frame, clear panel, picture, backing with folding stand and two retaining tabs. Insert the clear panel, picture facing the front of the frame, then backing. Keep the layers properly fitted. Close both retaining tabs, unfold the stand, then turn the assembly upright and release it. Both the frame and stand must rest on the table. The assembled frame may face any horizontal direction; no world heading is required. Each step must satisfy its prerequisites; correct any invalid placement before proceeding.',
}

def models(e):
    return e.sim.model._model, e.sim.data._data

def geoms(e, body):
    m, _ = models(e)
    cache = e._placement_geom_cache
    if body not in cache:
        bodies = {int(body)}
        for b in range(int(body)+1, m.nbody):
            if int(m.body_parentid[b]) in bodies:
                bodies.add(b)
        cache[body] = frozenset(g for g in range(m.ngeom)
                              if int(m.geom_bodyid[g]) in bodies
                              and (m.geom_contype[g] or m.geom_conaffinity[g]))
    return cache[body]

def geom_id(e, name):
    return e.sim.model.geom_name2id(name)

def object_body(e, obj):
    return e.sim.model.body_name2id(obj.root_body)

def contact(e, a, b, support=False):
    _, d = models(e)
    pairs=[c for c in d.contact[:d.ncon] if
           ((int(c.geom1) in a and int(c.geom2) in b) or
            (int(c.geom2) in a and int(c.geom1) in b))]
    if support and any(c.dist < -MAX_PENETRATION for c in pairs):return False
    return any(c.dist <= CONTACT_SLOP and
               (not support or abs(float(c.frame[2])) >= .5)
               for c in pairs)

def released(e, body):
    return not contact(e, geoms(e, body), e._placement_gripper_geoms)

def settled(e, body):
    m, d = models(e)
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(body), v, 0)
    return bool(np.linalg.norm(v[3:]) < MAX_LINEAR_SPEED and
                np.linalg.norm(v[:3]) < MAX_ANGULAR_SPEED)

def points(e, gid):
    """World collision vertices or conservative primitive boundary samples."""
    m, d = models(e)
    typ = int(m.geom_type[gid]); size = m.geom_size[gid]
    if typ == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(m.geom_dataid[gid]); start = int(m.mesh_vertadr[mesh])
        local = m.mesh_vert[start:start+int(m.mesh_vertnum[mesh])]
    elif typ == mujoco.mjtGeom.mjGEOM_CYLINDER:
        a = np.arange(64)*2*np.pi/64
        local = np.array([[size[0]*np.cos(t), size[0]*np.sin(t), z]
                          for t in a for z in (-size[1], size[1])])
    else:
        extent = size.copy()
        if typ == mujoco.mjtGeom.mjGEOM_SPHERE: extent[:] = size[0]
        if typ == mujoco.mjtGeom.mjGEOM_CAPSULE: extent = np.array([size[0],size[0],size[0]+size[1]])
        local = np.array([[x,y,z] for x in (-extent[0],extent[0])
                          for y in (-extent[1],extent[1]) for z in (-extent[2],extent[2])])
    return local @ d.geom_xmat[gid].reshape(3,3).T + d.geom_xpos[gid]

def body_points(e, body):
    return np.concatenate([points(e, g) for g in geoms(e, body)])

def over_surface(e, xy, gid, margin=EDGE_MARGIN):
    m, d = models(e)
    p = np.r_[xy, d.geom_xpos[gid,2]]
    q = (p-d.geom_xpos[gid]) @ d.geom_xmat[gid].reshape(3,3)
    if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return bool(np.linalg.norm(q[:2]) <= m.geom_size[gid,0]-margin)
    if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        return bool(np.all(np.abs(q[:2]) <= m.geom_size[gid,:2]-margin))
    raise ValueError('Unsupported target surface geometry')

def on_surface(e, body, gid, up=.96):
    _, d = models(e)
    return bool(d.xmat[body].reshape(3,3)[2,2] > up and
                over_surface(e, d.xipos[body,:2], gid) and
                body_points(e,body)[:,2].min() >= points(e,gid)[:,2].max()-MAX_PENETRATION and
                contact(e, geoms(e,body), {gid}, support=True) and
                released(e,body) and settled(e,body))

def over_body(e, xy, lower):
    hull = ConvexHull(body_points(e,lower)[:,:2])
    return bool(np.all(hull.equations[:,:2] @ xy + hull.equations[:,2] <= -EDGE_MARGIN))

def supported_layer(e, upper, lower, load=None):
    _, d = models(e)
    return bool(d.xipos[upper,2] > d.xipos[lower,2] and
                contact(e,geoms(e,upper),geoms(e,lower),support=True) and
                over_body(e, d.xipos[upper,:2] if load is None else load, lower) and
                released(e,upper) and settled(e,upper))

def bind(e, name, fn):
    setattr(e,name,MethodType(fn,e))

def apply(e, task, profile=PROFILE):
    if profile == 'original': return e
    if profile != PROFILE: raise ValueError('Unknown scoring profile: '+profile)
    if task not in TASKS: raise ValueError('No revised rules for '+task)
    if hasattr(e,'evaluation_scoring_profile'): raise RuntimeError('Scoring already selected')
    m,d = models(e)
    e._placement_geom_cache = {}
    e._placement_gripper_geoms = frozenset(g for g in range(m.ngeom)
        if (m.geom(g).name or '').startswith('gripper') and (m.geom_contype[g] or m.geom_conaffinity[g]))
    e.evaluation_scoring_profile = PROFILE
    e.evaluation_instruction = INSTRUCTIONS[task]
    if isinstance(getattr(e,'instruction',None),str):
        e.instruction = INSTRUCTIONS[task]
    e.evaluation_scoring_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    if task == 'table_setting':
        if e.asset_version != 5:
            raise ValueError('Supported-placement table contract currently covers asset version 5 only')
        def inside(self,name,i):
            target = next(g for g in geoms(self,self.mat_ids[i])
                          if self.sim.model.geom_id2name(g).endswith(('_base','_folded_linen')))
            return on_surface(self,self.ids[name],target,np.cos(np.deg2rad(15)))
        original_on = e.on
        def on(self,name,center,height=.006,radius=.035):
            if name == 'serving':
                return on_surface(self,self.ids[name],geom_id(self,'finish_base'),np.cos(np.deg2rad(15)))
            return original_on(name,center,height,radius)
        bind(e,'inside_setting',inside);bind(e,'on',on)
        # Derive public branch semantics for this version without editing the
        # frozen context file. Frame zero may be up to 2 mm above its resting
        # surface before gravity settles it. Preserve old tags as provenance.
        e.placement_original_initial_states=list(e.initial_states)
        e.placement_initial_reclassification=[]
        for i in range(3):
            b=e.ids['initial'+str(i)]
            target=next(g for g in geoms(e,e.mat_ids[i]) if m.geom(g).name.endswith(('_base','_folded_linen')))
            gap=body_points(e,b)[:,2].min()-points(e,target)[:,2].max()
            initially_placed=bool(over_surface(e,d.xipos[b,:2],target) and -.002<=gap<=.002
                                  and d.xmat[b].reshape(3,3)[2,2]>np.cos(np.deg2rad(15)))
            if initially_placed and e.initial_states[i]!='correct':
                e.placement_initial_reclassification.append(dict(setting=i,original=e.initial_states[i],effective='correct'))
                e.initial_states[i]='correct'
        e.placement_initial_settings = [bool(e.inside_setting('initial'+str(i),i)) for i in range(3)]

    elif task == 'water_recovery':
        original = e.measurements
        def measurements(self):
            v=original();bid=self.primary_id if self.primary else self.spare_id
            v['on_mat']=on_surface(self,bid,geom_id(self,'target_mat_base'),np.cos(np.deg2rad(10)))
            return v
        bind(e,'measurements',measurements)

    elif task == 'label_memory':
        original=e.measurements
        def measurements(self):
            v=original();_,d=models(self)
            low,high=sorted(self.package_ids,key=lambda b:d.xipos[b,2])
            total=(d.xipos[low,:2]*m.body_mass[low]+d.xipos[high,:2]*m.body_mass[high])/(m.body_mass[low]+m.body_mass[high])
            v['stacked']=bool(all(v['upright']) and all(v['released']) and
                on_surface(self,low,geom_id(self,'label_pad_base')) and
                over_surface(self,total,geom_id(self,'label_pad_base')) and supported_layer(self,high,low))
            return v
        bind(e,'measurements',measurements)

    elif task == 'mapping_memory':
        original=e.measurements
        def measurements(self):
            v=original();_,d=models(self);board=geom_id(self,'mapping_workmat_board')
            supported={b for b in self.part_ids if on_surface(self,b,board,.97)}
            for _ in range(3):
                supported |= {b for b in self.part_ids if b not in supported and
                              any(supported_layer(self,b,lower) for lower in supported)}
            v['on_board']=[bool(b in supported and over_surface(self,d.xipos[b,:2],board)
                               and d.xmat[b].reshape(3,3)[2,2]>.97) for b in self.part_ids]
            return v
        def stack_valid(self):
            seq=self.history.sequence
            if len(seq)!=4 or set(seq)!=set(range(4)) or seq[0]>1 or seq[3]>1 or set(seq[1:3])!={2,3}:return False
            m,d=models(self);ids=[self.part_ids[i] for i in seq];board=geom_id(self,'mapping_workmat_board')
            if not on_surface(self,ids[0],board,.97):return False
            for j in range(1,4):
                load=np.average(d.xipos[ids[j:],:2],axis=0,weights=m.body_mass[ids[j:]])
                if not supported_layer(self,ids[j],ids[j-1],load):return False
            load=np.average(d.xipos[ids,:2],axis=0,weights=m.body_mass[ids])
            v=self.measurements()
            return bool(over_surface(self,load,board) and all(v['on_board']) and all(v['released']))
        bind(e,'measurements',measurements);bind(e,'stack_valid',stack_valid)

    elif task == 'purse_memory':
        original=e.measurements
        def measurements(self):
            v=original();m,d=models(self);floor=geom_id(self,'memory_cabinet_base');back=geom_id(self,'memory_cabinet_back')
            for i,b in enumerate(self.purse_ids):
                slot=int(self.slot_assignment[i]);lo=geom_id(self,'memory_cabinet_divider_'+str(slot));hi=geom_id(self,'memory_cabinet_divider_'+str(slot+1))
                # All cabinet geoms share the cabinet frame; use world bounds
                # transformed into the floor frame for randomized placement.
                rot=d.geom_xmat[floor].reshape(3,3);origin=d.geom_xpos[floor]
                q=(body_points(self,b)-origin)@rot
                back_inner=((d.geom_xpos[back]-origin)@rot)[0]-m.geom_size[back,0]
                ymin=((d.geom_xpos[lo]-origin)@rot)[1]+m.geom_size[lo,1]
                ymax=((d.geom_xpos[hi]-origin)@rot)[1]-m.geom_size[hi,1]
                fits=np.all(q[:,0]>=-m.geom_size[floor,0]-.001) and np.all(q[:,0]<=back_inner+.001) and np.all(q[:,1]>=ymin-.001) and np.all(q[:,1]<=ymax+.001)
                v['stored'][i]=bool(fits and on_surface(self,b,floor,.99))
            return v
        bind(e,'measurements',measurements)

    elif task == 'connector_recovery':
        original=e._post_action
        def post_action(self,action):
            h=getattr(self,'recovery_history',None)
            if h is not None and self.extracted and not h['bridge_staged']:
                b=self.ids['connector'];gid=geom_id(self,'housing_base');m,d=models(self)
                local=(body_points(self,b)-d.geom_xpos[gid])@d.geom_xmat[gid].reshape(3,3)
                clear=bool(np.any(local.min(0)[:2]>m.geom_size[gid,:2]+.01) or np.any(local.max(0)[:2]<-m.geom_size[gid,:2]-.01))
                table=geom_id(self,'table_collision')
                if clear and released(self,b) and settled(self,b) and over_surface(self,d.xipos[b,:2],table) and contact(self,geoms(self,b),{table},support=True):
                    h['bridge_staged']=True
                    self.events.append(dict(event='bridge_staged',time=float(d.time),scoring_profile=PROFILE))
            # Native method still checks extraction, pillar dependencies and lid order.
            # Its old staging condition must not admit a non-supported placement.
            if h is not None and not h['bridge_staged']:
                # Use a separate native-method version with only its staging
                # clause disabled; installed by _connector_native_post below.
                return self._placement_native_post(action)
            return original(action)
        # Reuse native history code verbatim except the obsolete staging gate.
        import ast,inspect,textwrap
        src=textwrap.dedent(inspect.getsource(type(e)._post_action));tree=ast.parse(src)
        replacements=0
        for node in ast.walk(tree):
            if isinstance(node,ast.If) and isinstance(node.test,ast.BoolOp):
                test=ast.unparse(node.test)
                if "h['bridge_staged']" in test and 'np.linalg.norm(p[:2]' in test:
                    node.test=ast.Constant(False);replacements+=1
        if replacements!=1:raise RuntimeError('Connector staging source changed; review required')
        # Zero-argument super requires the class closure normally supplied by Python.
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='super' and not node.args:
                node.args=[ast.Name('_NativeConnector',ast.Load()),ast.Name('self',ast.Load())]
        ast.fix_missing_locations(tree)
        ns=dict(type(e)._post_action.__globals__,_NativeConnector=type(e))
        exec(compile(tree,'<connector-supported-placement>','exec'),ns)
        e._placement_native_post=MethodType(ns['_post_action'],e)
        bind(e,'_post_action',post_action)

    elif task == 'bench_assembly':
        original=e.status
        def status(self):
            v=original();m,d=models(self)
            half=np.array([self.top_length/2+.013,self.top_depth/2+.003])
            feet=[geom_id(self,f'{side}_foot{sign}') for side in ('left','right') for sign in (-1,1)]
            inside=all(np.all(np.abs(points(self,g)[:,:2]-self.destination)<=half+.002) for g in feet)
            support=all(contact(self,{g},{geom_id(self,'table_collision')},support=True) for g in feet)
            bodies=[int(m.geom_bodyid[feet[0]]),int(m.geom_bodyid[feet[2]])]
            v['at_target']=bool(inside and support and all(settled(self,b) for b in bodies))
            v['feet_supported']=bool(support)
            v['success']=bool(v['geometry']['geometry_assembled'] and v['at_target'] and v['released'] and support and self.top_seen and self.transfer_seen and len(self.frames_seen)==2 and not self.violations)
            return v
        bind(e,'status',status)

    elif task == 'picture_frame_assembly':
        original=e.geometry
        def geometry(self):
            v=original();_,r=self.pose('frame')
            v['upright']=bool(r[2,0]<-.78 and abs(r[2,1])<.15)
            return v
        bind(e,'geometry',geometry)

    # Record the active protocol in host diagnostics, even with frozen env code.
    for name in ('status','evaluator_status'):
        if not hasattr(e,name):continue
        diagnostic=getattr(e,name)
        def tagged(self,_original=diagnostic):
            v=dict(_original());v['evaluation_scoring_profile']=PROFILE
            v['evaluation_scoring_sha256']=self.evaluation_scoring_sha256
            return v
        bind(e,name,tagged)
    return e
