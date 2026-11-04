"""Conservative contact/absorption approximation for the single-pad diagnostic.

Soil units are mg, water units ml. Cleaning, rinsing and drain-plate squeezing
are process approximations; no fluid or deformable-cloth solver is claimed.
This module is independent of robosuite so the same visual code runs on Windows.
"""
import numpy as np
from PIL import Image
import mujoco

SHAPE=(48,64)
X=np.linspace(-.46,.18,SHAPE[1]);Y=np.linspace(-.24,.24,SHAPE[0])
XX,YY=np.meshgrid(X,Y)
REGIONS={'first':YY<0,'second':YY>=0}
SOIL_PIXEL_LIMIT=.025
SOIL_TOTAL_LIMIT=.55
WATER_PIXEL_LIMIT=.006
WATER_TOTAL_LIMIT=.20


class SurfaceProcess:
    def __init__(self,condition=None):
        condition=condition or {}
        rng=np.random.default_rng(23);noise=rng.uniform(.85,1.12,SHAPE)
        first=condition.get('first',{});second=condition.get('second',{})
        def stain(values,cx,cy,rx,ry,load):
            return load*values.get('load_scale',1.)*np.exp(-2*(
                ((XX-cx-values.get('dx',0.))/(rx*values.get('size_x',1.)))**2+
                ((YY-cy-values.get('dy',0.))/(ry*values.get('size_y',1.)))**2))
        a=stain(first,-.30,-.135,.067,.043,.60)
        b=stain(second,-.255,.070,.046,.023,.72)
        if condition.get('edge_seed') is not None:noise*=np.random.default_rng(condition['edge_seed']).uniform(.99,1.01,SHAPE)
        self.soil=(a+b)*noise;self.soil[self.soil<.025]=0
        self.water=np.zeros(SHAPE);self.hardness=(b>.02).astype(float)*second.get('hardness',1.)
        self.wet_dose=np.zeros(SHAPE);self.coverage=np.zeros(SHAPE)
        self.loads=np.zeros((1,2));self.moisture=np.array([[.12,0.]])
        self.capacity=18.;self.water_capacity=12.
        self.tank_water=70.;self.basin_water=0.;self.basin_soil=0.
        self.table_supply=np.zeros(2);self.rinse_supply=0.;self.spill_water=0.
        self.removed=0.;self.redeposited=0.;self.rinsed=0.;self.squeezed=0.
        self.contact_steps=0;self.initial_soil=float(self.soil.sum());self.initial_water=70.12
        self.stream=np.zeros(7)
        self.time=0.;self.drain_rate=0.;self.compression=0.

    def advance(self,dt=.05):
        self.time+=dt;self.drain_rate=0.;self.compression=0.
        self.wet_dose+=dt*np.minimum(1.,self.water/.025)
        self.stream[:]=0

    def contact(self,tool,p,r,moving,dt=.05):
        local=np.stack([XX-p[0],YY-p[1]],-1)@r[:2,:2]
        mask=(abs(local[:,:,0])<.046)&(abs(local[:,:,1])<.030)
        if not mask.any():return
        self.contact_steps+=1;self.coverage[mask]+=dt
        soil=self.soil[mask];water=self.water[mask]
        saturation=self.loads[0,0]/self.capacity
        if moving and saturation>.68:
            smear=np.maximum(.18-soil,0)*(1-np.exp(-dt*3.))
            smear*=min(1.,self.loads[0,0]/max(smear.sum(),1e-12))
            soil+=smear;self.loads[0,0]-=smear.sum();self.redeposited+=float(smear.sum())
        softness=1-self.hardness[mask]*np.exp(-3.*self.wet_dose[mask])
        removed=soil*(1-np.exp(-dt*14))*np.maximum(.0003,softness)*max(.04,1-saturation)
        removed*=min(1.,max(0.,self.capacity-self.loads[0,0])/max(removed.sum(),1e-12))
        soil-=removed;self.loads[0,0]+=removed.sum();self.removed+=float(removed.sum())
        # Sorption equilibrates with pad wetness; a squeezed pad absorbs water,
        # a wet pad can leave a film. Transfer always has a source and sink.
        equilibrium=max(0.,self.moisture[0,0]-.35)*.005
        delta=(water-equilibrium)*(1-np.exp(-dt*3))
        positive=np.maximum(delta,0);negative=np.maximum(-delta,0)
        positive*=min(1.,max(0.,self.water_capacity-self.moisture[0,0])/max(positive.sum(),1e-12))
        negative*=min(1.,self.moisture[0,0]/max(negative.sum(),1e-12))
        water+=negative-positive;self.moisture[0,0]+=positive.sum()-negative.sum()
        self.soil[mask]=soil;self.water[mask]=water

    def supply(self,amount,spout,hit,onto_pad=False,in_basin=False):
        amount=min(amount,self.tank_water)
        if amount<=0:return
        self.tank_water-=amount;self.stream=np.r_[spout,hit,amount/.05]
        if onto_pad:
            removed=self.loads[0,0]*(1-np.exp(-amount*1.7))
            self.loads[0,0]-=removed;self.basin_soil+=removed;self.rinsed+=removed
            retained=min(amount,max(0.,self.water_capacity-self.moisture[0,0]))
            self.moisture[0,0]+=retained;self.basin_water+=amount-retained;self.rinse_supply+=amount
        elif in_basin:self.basin_water+=amount;self.rinse_supply+=amount
        elif X[0]<hit[0]<X[-1] and Y[0]<hit[1]<Y[-1]:
            weights=np.exp(-((XX-hit[0])**2+(YY-hit[1])**2)/(2*.025**2))
            weights[weights<.02]=0;weights/=weights.sum();self.water+=amount*weights
            self.table_supply[int(hit[1]>0)]+=amount
        else:self.spill_water+=amount

    def squeeze(self,compression,dt=.05):
        self.compression=compression
        if compression<.002:return
        # Resistive drainage takes several seconds under load. The emitted
        # stream uses this exact transfer rate, not an animation phase label.
        out=max(0.,self.moisture[0,0]-.12)*(1-np.exp(-dt*1.6))
        self.moisture[0,0]-=out;self.basin_water+=out;self.squeezed+=out
        self.drain_rate=out/dt

    def snapshot(self):
        return np.stack([self.soil,self.water,self.hardness,self.wet_dose,self.coverage]),np.stack([self.loads,self.moisture])

    def resources(self):
        return np.r_[self.tank_water,self.basin_water,self.basin_soil,self.stream,self.time,self.drain_rate,self.compression]

    def region(self,name):
        mask=REGIONS[name];s=self.soil[mask];w=self.water[mask]
        return dict(soil_mg=float(s.sum()),soil_max_mg=float(s.max()),water_ml=float(w.sum()),water_max_ml=float(w.max()),
            clean=bool(s.max()<SOIL_PIXEL_LIMIT and s.sum()<SOIL_TOTAL_LIMIT and w.max()<WATER_PIXEL_LIMIT and w.sum()<WATER_TOTAL_LIMIT),
            soil_clean=bool(s.max()<SOIL_PIXEL_LIMIT and s.sum()<SOIL_TOTAL_LIMIT))

    def report(self):
        soil=self.soil.sum()+self.loads.sum()+self.basin_soil
        water=self.water.sum()+self.moisture.sum()+self.basin_water+self.tank_water+self.spill_water
        return dict(first=self.region('first'),second=self.region('second'),pad_soil_mg=float(self.loads.sum()),pad_water_ml=float(self.moisture.sum()),
            tank_water_ml=self.tank_water,basin_water_ml=self.basin_water,basin_soil_mg=self.basin_soil,
            table_water_supplied_ml=self.table_supply.tolist(),rinse_water_ml=self.rinse_supply,spill_water_ml=self.spill_water,
            soil_removed_mg=self.removed,soil_redeposited_mg=self.redeposited,soil_rinsed_mg=self.rinsed,
            water_squeezed_ml=self.squeezed,contact_steps=self.contact_steps,
            soil_conservation_error_mg=float(soil-self.initial_soil),water_conservation_error_ml=float(water-self.initial_water))


def surface_rgb(soil,water):
    grain=.006*np.sin(XX*320)+.003*np.sin(XX*731+YY*3)
    base=np.empty((*SHAPE,3));base[:]=[.78,.71,.59];base+=grain[:,:,None]
    density=np.where(REGIONS['second'],1-np.exp(-soil*7),soil*2.2)
    a=np.clip(density,0,.94)[:,:,None]
    rgb=base*(1-a)+np.array([.24,.10,.025])*a
    # Brown, matte pigment and a cool translucent water film have separate
    # appearance. Menisci and reflected light follow actual wet-cell edges.
    wet=1-np.exp(-np.maximum(water-.002,0)/.012)
    edge=np.maximum.reduce([abs(wet-np.roll(wet,1,0)),abs(wet-np.roll(wet,1,1))])
    # Do not tint opaque brown residue into the same blue-grey as clear water.
    # Pigment remains readable through the surrounding transparent film.
    alpha=(wet*.48*np.exp(-soil*45))[:,:,None]
    rgb=rgb*(1-alpha)+np.array([.32,.58,.70])*alpha
    clear=np.exp(-soil*65)
    highlights=np.clip(edge*1.4+wet*np.maximum(0,np.sin(XX*95+YY*42))**24*.32,0,.80)*clear
    rgb=rgb*(1-highlights[:,:,None])+np.array([.90,.97,1.])*highlights[:,:,None]
    return np.asarray(Image.fromarray(np.uint8(np.clip(rgb[::-1],0,1)*255)).resize((640,480),Image.Resampling.BILINEAR)).copy()


def apply_surface(model,surface,tools,context=None,resources=None):
    tex=model.texture('surface_texture').id;start=model.tex_adr[tex]
    rgb=surface_rgb(surface[0],surface[1]);model.tex_data[start:start+rgb.size]=rgb.ravel()
    if context is not None:mujoco.mjr_uploadTexture(model,context,tex)
    alpha=min(.88,float(tools[0,0,0])/18)
    clean=np.array([.86,.72,.28]);dirty=clean*(1-alpha)+np.array([.24,.10,.025])*alpha
    for name in ('sponge_face0','sponge_face1','sponge_pad_visual'):
        model.geom_rgba[model.geom(name).id,:3]=dirty
    if resources is not None:
        tank,water,soil=resources[:3]
        g=model.geom('jug_water').id;model.geom_size[g,1]=max(.0001,.04*tank/70)
        model.geom_pos[g,2]=.012+model.geom_size[g,1]
        model.geom_rgba[g,3]=.7 if tank>.01 else 0
        g=model.geom('basin_water').id
        model.geom_pos[g,2]=.008+min(.016,water*.0003)
        pigment=min(.72,soil/55)
        color=np.array([.32,.66,.79])*(1-pigment)+np.array([.35,.20,.07])*pigment
        # Actual volume / basin floor area, plus a thin visible meniscus.
        level=.010+water*1e-6/(.174*.152)
        model.geom_pos[g,2]=level
        model.geom_size[g,2]=max(.00015,water*1e-6/(.174*.152)/2)
        model.geom_rgba[g]=[*color,.78 if water>.01 else 0]
        start,end,rate=resources[3:6],resources[6:9],resources[9]
        t=float(resources[10]) if len(resources)>10 else 0.
        drain=float(resources[11]) if len(resources)>11 else 0.
        for i in range(8):
            g=model.geom(f'water_stream{i}').id
            v=((i/8+t*1.8)%1.)
            model.geom_pos[g]=start+(end-start)*v
            model.geom_size[g]=[.0023,.0023,.0045]
            model.geom_rgba[g]=[.64,.85,.95,.85 if rate>0 else 0]
        g=model.geom('pour_thread').id
        model.geom_pos[g]=(start+end)/2
        model.geom_size[g]=[.0018,max(.001,abs(start[2]-end[2])/2),0]
        model.geom_rgba[g,3]=.48 if rate>0 else 0
        # The basin is visible through a slatted plate and translucent walls.
        # Glints and expanding impact rings stay on its recorded water surface.
        for i in range(9):
            g=model.geom(f'basin_glint{i}').id
            model.geom_pos[g]=[-.070+(i%3)*.069,-.058+(i//3)*.056,level+.001]
            model.geom_rgba[g,3]=(.35+.22*np.sin(t*3+i)) if water>.01 else 0
        for side in (-1,1):
            # The squeezed flux contains water, not the already accumulated
            # basin sediment; use clear-water optics for this outgoing stream.
            g=model.geom(f'drain_thread_{side}').id
            compression=float(resources[12]) if len(resources)>12 else 0.
            source=np.array([-.048,side*.021,.043-compression])
            sink=np.array([-.077,side*.046,level+.001])
            direction=sink-source;length=float(np.linalg.norm(direction));unit=direction/max(length,1e-9)
            quat=np.r_[1+unit[2],-unit[1],unit[0],0.];quat/=max(np.linalg.norm(quat),1e-9)
            model.geom_pos[g]=(source+sink)/2;model.geom_quat[g]=quat
            model.geom_size[g]=[.0018,length/2,0]
            model.geom_rgba[g]=[.62,.85,.96,.80 if drain>.015 else 0]
            for i in range(10):
                g=model.geom(f'drain_drop_{side}_{i}').id
                v=(i/10+t*2.3)%1.
                model.geom_pos[g]=[-.048-.028*v,side*(.021+.025*v),.043-.030*v*v]
                model.geom_size[g]=[.0021,.0021,.0038]
                model.geom_rgba[g]=[.68,.88,.98,.95 if drain>.015 else 0]
        for i in range(24):
            g=model.geom(f'basin_ripple{i}').id
            angle=i*2*np.pi/24;radius=.022+.012*np.sin(t*5)**2
            model.geom_pos[g]=[-.055+radius*np.cos(angle),radius*np.sin(angle),level+.0008]
            model.geom_rgba[g,3]=.65 if water>.01 and (rate>0 or drain>.015) else 0
        # Thin glossy water patches; no collision or additional liquid state.
        for j in range(0,SHAPE[0],2):
            for i in range(0,SHAPE[1],2):
                g=model.geom(f'wet_patch_{j}_{i}').id
                w=float(surface[1,j:j+2,i:i+2].mean());s=float(surface[0,j:j+2,i:i+2].mean())
                amount=float(np.clip((w-.003)/.024,0,1))
                model.geom_rgba[g]=[.52,.78,.87,.08*amount*np.exp(-s*45)]
                model.geom_size[g]=[.0105,.0105,.00005]
