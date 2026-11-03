"""Reduced free-surface model for nearly full cylindrical cups.

This is a hydrostatic/first-slosh-mode approximation, not SPH. The surface
responds to measured cup acceleration and attitude; flow crosses the real rim
according to a broad-crested-weir law. All lost volume is retained as outflow
parcels. No event timer or task phase triggers flow. Nominal liquid mass is
included in the rigid cup; this is a one-way fluid approximation, valid only
for small losses. Causal QA must report that limitation and the actual losses.
"""
import numpy as np


class CupWater:
    radius=.0265
    bottom=.006
    rim=.063
    rho=1000.

    def __init__(self,freeboard=.0005):
        self.area=np.pi*self.radius**2
        self.initial_volume=self.area*(self.rim-self.bottom-freeboard)
        self.volume=self.initial_volume
        self.slope=np.zeros(2);self.slope_velocity=np.zeros(2)
        self.previous_velocity=None;self.filtered_acceleration=np.zeros(2)
        self.theta=(np.arange(64)+.5)*2*np.pi/64
        self.xy=self.radius*np.column_stack((np.cos(self.theta),np.sin(self.theta)))
        self.parcels=[];self.surface_normal=np.array([0.,0.,1.]);self.total_outflow=0.
        self.trace=[]

    def step(self,time,dt,position,rotation,velocity):
        if self.previous_velocity is None:self.previous_velocity=velocity.copy()
        acceleration=(velocity[:2]-self.previous_velocity[:2])/dt
        self.previous_velocity=velocity.copy()
        self.filtered_acceleration+=(1-np.exp(-dt/.04))*(acceleration-self.filtered_acceleration)
        # First circular slosh mode: k R=1.841, omega²=g k tanh(k h).
        height=max(.001,self.volume/self.area);k=1.841/self.radius
        omega=np.sqrt(9.81*k*np.tanh(k*height))
        target=self.filtered_acceleration/9.81
        self.slope_velocity+=dt*(omega**2*(target-self.slope)-2*.35*omega*self.slope_velocity)
        self.slope+=dt*self.slope_velocity
        normal=np.r_[self.slope,1.];normal/=np.linalg.norm(normal)
        local=rotation.T@normal
        if local[2]<=.25:raise RuntimeError('Cup tilt outside small-angle water model validity')
        self.surface_normal=normal
        surface=self.bottom+height-(self.xy@local[:2])/local[2]
        head=np.maximum(0,surface-self.rim)
        arc=2*np.pi*self.radius/len(head)
        flux=(2./3.)*.62*np.sqrt(2*9.81)*head**1.5*arc
        amounts=flux*dt
        if amounts.sum()>self.volume:amounts*=self.volume/amounts.sum()
        loss=float(amounts.sum());self.volume-=loss;self.total_outflow+=loss
        if loss>0:
            # One weighted parcel per solver step, conserving the actual
            # integral rim flow, with velocity inherited from the cup.
            edge=np.average(self.xy,axis=0,weights=amounts)
            # Resolve the thin rim as a weir of negligible crossing time;
            # discharged parcels emerge at its outer face.
            edge*=.032/max(1e-12,np.linalg.norm(edge))
            local_out=np.r_[edge,self.rim]
            p=position+rotation@local_out
            outward=rotation@np.r_[local_out[:2]/self.radius,0.]
            speed=np.sqrt(2*9.81*float(head.max()))
            self.parcels.append([float(time),loss,*p.tolist(),*(velocity+outward*speed).tolist()])
        return [self.volume,self.total_outflow,*normal.tolist(),self.bottom+self.volume/self.area,float(head.max())]

    def conservation_error(self):
        return abs(self.volume+sum(p[1] for p in self.parcels)-self.initial_volume)
