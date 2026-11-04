"""Reconstruct recorded reservoir and parcel visuals without fluid stepping."""
import numpy as np
import copy
from xml.etree import ElementTree as ET

COLORS=np.array([[.48,.025,.055,1]]*4)
BREADS=np.array([[-.21,.12,.819],[-.21,-.12,.819],[-.39,.12,.819],[-.39,-.12,.819]])
N=64
SPAN=.055


def augment_surface_visual(root):
    """Add only visual heightfields for kernel-smoothed deposited parcels."""
    asset=root.find('asset');world=root.find('worldbody')
    # The keyed tool's source geoms are collision shapes; mirror those exact
    # shapes into the visual group without modifying mass or dynamics.
    tool=world.find("body[@name='opener']")
    if tool is not None and tool.find("geom[@name='opener_ring0']") is not None:
        for geom in list(tool.findall('geom')):
            visual=copy.deepcopy(geom);visual.set('name',geom.get('name')+'_visual')
            visual.set('group','1');visual.set('contype','0');visual.set('conaffinity','0');visual.set('mass','0')
            tool.append(visual)
    for i,b in enumerate(BREADS):
        ET.SubElement(asset,'hfield',name=f'jam_surface{i}',nrow=str(N),ncol=str(N),size=f'{SPAN} {SPAN} .06 .0001')
        ET.SubElement(asset,'material',name=f'jam_gloss{i}',rgba=' '.join(map(str,COLORS[i])),specular='.4',shininess='.6')
        ET.SubElement(world,'geom',name=f'jam_surface{i}',type='hfield',hfield=f'jam_surface{i}',
                      pos=f'{b[0]} {b[1]} .798',material=f'jam_gloss{i}',group='1',contype='0',conaffinity='0',mass='0')


class JamVisual:
    def __init__(self,model,count):
        self.model=model
        self.fill=[model.geom(f'jar{i}_jam_fill').id for i in range(4)]
        self.parcels=np.array([model.geom(f'jam_parcel{k}').id for k in range(count)])
        self.fields=[model.hfield(f'jam_surface{i}').id for i in range(4)]
        x=np.arange(-6,7);self.kernel=np.exp(-.5*(x/2.3)**2);self.kernel/=self.kernel.sum()
    def apply(self,material,positions,owners):
        m=self.model
        for i,g in enumerate(self.fill):
            height=max(.0002,material[i,0]*1e-6/(np.pi*.027**2))
            m.geom_size[g,1]=height/2;m.geom_pos[g,2]=.008+height/2
        valid=np.isfinite(positions[:,0])&(owners>=0)
        m.geom_rgba[self.parcels,3]=0
        ids=self.parcels[valid]
        m.geom_pos[ids]=positions[valid];m.geom_rgba[ids]=COLORS[owners[valid]]
        for j,b in enumerate(BREADS):
            mask=valid&(owners==j)&(abs(positions[:,0]-b[0])<.045)&(abs(positions[:,1]-b[1])<.044)&(positions[:,2]<b[2]+.014)
            m.geom_rgba[self.parcels[mask],3]=0
            grid=np.zeros((N,N),np.float64)
            if mask.any():
                xy=(positions[mask,:2]-b[:2]+SPAN)/(2*SPAN)*(N-1)
                ix=np.floor(xy[:,0]).astype(int);iy=np.floor(xy[:,1]).astype(int)
                fx=xy[:,0]-ix;fy=xy[:,1]-iy
                for dx,dy,w in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)]:
                    np.add.at(grid,(iy+dy,ix+dx),w)
                padded=np.pad(grid,((0,0),(6,6)));grid=sum(w*padded[:,k:k+N] for k,w in enumerate(self.kernel))
                padded=np.pad(grid,((6,6),(0,0)));grid=sum(w*padded[k:k+N,:] for k,w in enumerate(self.kernel))
                grid*=mask.sum()*.20e-6/(grid.sum()*(2*SPAN/(N-1))**2)
            h=self.fields[j];adr=m.hfield_adr[h]
            surface=np.where(grid>1e-6,grid+b[2]-.798,0.)
            m.hfield_data[adr:adr+N*N]=(surface/.06).ravel()
    def upload(self,context):
        import mujoco
        for field in self.fields:mujoco.mjr_uploadHField(self.model,context,field)
