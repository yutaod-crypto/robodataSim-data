"""Shared geometry description for vase mesh construction and containment scoring."""
import numpy as np
import xml.etree.ElementTree as E
from custom_tasks.allocation_assets import words

PROFILES={
 'small':dict(shape='narrow-neck glass bud vase',wall=.004,floor=.008,levels=[[.008,.040,.040],[.026,.046,.046],[.060,.043,.043],[.091,.027,.027],[.115,.023,.023],[.127,.024,.024]]),
 'large':dict(shape='wide-mouth oval glass vase',wall=.004,floor=.008,levels=[[.008,.060,.052],[.032,.067,.058],[.070,.069,.060],[.105,.065,.057],[.132,.061,.053],[.144,.062,.054]])}

def radii(profile,z):
    a=np.asarray(profile['levels']);return np.array([np.interp(z,a[:,0],a[:,i]) for i in [1,2]])

def volume_table(profile):
    """Integrated elliptical cavity volume in mL, consistent with shell profile."""
    z=np.linspace(profile['floor'],profile['levels'][-1][0],513)
    a=np.asarray(profile['levels']);area=np.pi*np.interp(z,a[:,0],a[:,1])*np.interp(z,a[:,0],a[:,2])
    return z,np.r_[0,np.cumsum((area[1:]+area[:-1])/2*np.diff(z))]*1e6

def wall_mesh(asset,profile,color):
    """Convex collision wedges, plus continuous outer/inner visual surface."""
    levels=np.asarray(profile['levels']);wall=profile['wall'];N=48
    for band,(a,b) in enumerate(zip(levels[:-1],levels[1:])):
        for j in range(N):
            pts=[]
            for z,rx,ry in [a,b]:
                for offset in [0,wall]:
                    for t in [j*2*np.pi/N,(j+1)*2*np.pi/N]:pts.append([(rx+offset)*np.cos(t),(ry+offset)*np.sin(t),z])
            name=f'wall_mesh_{band}_{j}'
            E.SubElement(asset.assets,'mesh',name=name,vertex=words(np.ravel(pts)))
            asset.geom('mesh',[0,0,0],[1],color,name=f'wall_{band}_{j}',mesh=name)
    # Normals interpolate over one watertight, hollow visual shell.
    vertices=[]
    for side in [0,wall]:
        for z,rx,ry in levels:
            for t in np.arange(N)*2*np.pi/N:vertices.append([(rx+side)*np.cos(t),(ry+side)*np.sin(t),z])
    faces=[];L=len(levels)
    for side in range(2):
        for band in range(L-1):
            for j in range(N):
                a=side*L*N+band*N+j;b=side*L*N+band*N+(j+1)%N;c=a+N;d=b+N
                faces.extend([[a,c,b],[b,c,d]] if side==0 else [[a,b,c],[b,d,c]])
    for band in [0,L-1]:
        for j in range(N):
            a=band*N+j;b=band*N+(j+1)%N;c=a+L*N;d=b+L*N
            faces.extend([[a,b,c],[b,d,c]])
    E.SubElement(asset.assets,'mesh',name='ceramic_shell',vertex=words(np.ravel(vertices)),face=' '.join(map(str,np.ravel(faces))))
    asset.geom('mesh',[0,0,0],[1],color,mesh='ceramic_shell',collision=False,name='ceramic_surface')
    # Collision wedges already have visual duplicates disabled by the loader below.
