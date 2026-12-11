"""Rigid flowers and genuinely hollow, profile-driven ceramic vases."""
from pathlib import Path
import numpy as np
import json
import xml.etree.ElementTree as E
from .shape import PROFILES,wall_mesh,radii,volume_table
from custom_tasks.allocation_assets import Asset,words
ROOT=Path(__file__).resolve().parent
TYPES=('sunflower','tulip')
COLORS={'sunflower':[.98,.67,.07,1],'tulip':[.85,.22,.42,1]}
RADII={'small':.052,'large':.075}

def build():
    for kind in TYPES:
        a=Asset(kind)
        angles=np.arange(8)*np.pi/4+np.pi/8
        vertices=[[.006*np.cos(t),.006*np.sin(t),z] for z in [0,.18] for t in angles]
        E.SubElement(a.assets,'mesh',name='stem_octagon',vertex=words(np.ravel(vertices)))
        a.geom('mesh',[0,0,0],[1],[.16,.34,.11,1],mesh='stem_octagon',mass='.025',name='stem')
        # Bare, slightly thicker stem section is an accessible side pinch.
        a.geom('cylinder',[0,0,.127],[.008,.022],[.19,.38,.12,1],mass='.004',name='grasp')
        a.geom('ellipsoid',[.009,0,.088],[.018,.006,.004],[.23,.48,.16,1],euler=[0,-.4,0],collision=False)
        a.geom('ellipsoid',[-.01,0,.075],[.018,.006,.004],[.26,.51,.18,1],euler=[0,.4,0],collision=False)
        if kind=='sunflower':
            a.geom('ellipsoid',[0,0,.19],[.009,.009,.006],[.24,.12,.045,1],mass='.004')
            for j,t in enumerate(np.linspace(0,2*np.pi,10,endpoint=False)):
                a.geom('ellipsoid',[.013*np.cos(t),.013*np.sin(t),.187],[.01,.005,.003],COLORS[kind],euler=[0,0,t],collision=False)
        else:
            a.geom('ellipsoid',[0,0,.187],[.014,.014,.018],COLORS[kind],mass='.007')
            for j,t in enumerate(np.linspace(0,2*np.pi,5,endpoint=False)):
                a.geom('ellipsoid',[.008*np.cos(t),.008*np.sin(t),.195],[.006,.006,.014],[.97,.39,.55,1],collision=False)
        a.save(ROOT/(kind+'.xml'))
    for kind,profile in PROFILES.items():
        a=Asset('vase_'+kind);color=[.70,.90,.95,.20] if kind=='small' else [.86,.93,.91,.20]
        rx,ry=profile['levels'][0][1:];h=profile['floor']
        a.geom('cylinder',[0,0,h/2],[max(rx,ry)+profile['wall'],h/2],color,name='floor')
        wall_mesh(a,profile,color)
        zs,vs=volume_table(profile);height=float(np.interp(vs[-1]*.25,vs,zs));rx,ry=radii(profile,height)+profile['wall']+.001
        for j,t in enumerate(np.linspace(0,2*np.pi,48,endpoint=False)):
            a.geom('sphere',[rx*np.cos(t),ry*np.sin(t),height],[.0015],[.15,.32,.39,1],collision=False,name='water_mark'+str(j))
        a.save(ROOT/('vase_'+kind+'.xml'))
    # Tapered glass pitcher, open mouth and continuous loop handle.
    jug=dict(wall=.0035,floor=.008,levels=[[.008,.046,.046],[.035,.047,.047],[.080,.050,.050],[.125,.054,.054],[.163,.057,.057]])
    a=Asset('water');a.geom('cylinder',[0,0,.004],[.050,.004],[.70,.86,.90,.28],name='floor',mass='.09')
    wall_mesh(a,jug,[.79,.92,.95,.14])
    # Small open pouring channel connected to the upper rim.
    a.geom('box',[.062,0,.162],[.015,.013,.0025],[.75,.89,.93,.5],name='spout',mass='.008')
    for y in [-.014,.014]:a.geom('box',[.064,y,.166],[.013,.002,.006],[.76,.90,.93,.45],name='spout_side'+str(y),mass='.004')
    points=[[-.052,0,.137],[-.074,0,.145],[-.097,0,.130],[-.100,0,.083],[-.090,0,.052],[-.049,0,.042]]
    for j,(u,v) in enumerate(zip(points,points[1:])):
        a.geom('capsule',[0,0,0],[.007], [.60,.79,.84,.70],fromto=u+v,name='handle_curve'+str(j),mass='.012',friction='2.5 .015 .006',condim='6')
    # Flat-sided contact section on the outer handle, joined to the curved loop.
    a.geom('box',[-.099,0,.105],[.007,.010,.019],[.55,.74,.78,.85],name='handle_grip',mass='.012',friction='2.5 .015 .006',condim='6')
    # Thin rim highlights keep the open mouth readable through transparent walls.
    for t in np.linspace(0,2*np.pi,64,endpoint=False):
        a.geom('sphere',[.059*np.cos(t),.059*np.sin(t),.163],[.0016],[.73,.90,.94,.6],collision=False)
    for i in range(24):
        a.geom('cylinder',[0,0,.012+i*.007],[.044,.005],[.09,.44,.87,.55],name='fill'+str(i),collision=False)
    a.save(ROOT/'water.xml')
    (ROOT/'geometry.json').write_text(json.dumps(dict(version='flowers-v5-glass-pitcher',profiles=PROFILES,flowers_per_type=4,water_target_fraction=.25,water_reserve_factor=1.18,jug_profile=jug,jug_mouth=[.073,0,.167],jug_grasp=[-.099,0,.109]),indent=2))
    # One low tray, with two continuous rails raising stems for finger clearance.
    a=Asset('flower_tray')
    a.geom('box',[0,0,.003],[.132,.166,.003],[.48,.36,.24,1],name='floor')
    for x in [-.135,.135]:a.geom('box',[x,0,.009],[.003,.17,.009],[.58,.44,.29,1])
    for y in [-.17,.17]:a.geom('box',[0,y,.009],[.135,.004,.009],[.58,.44,.29,1])
    for x in [-.066,.070]:
        a.geom('box',[x,0,.019],[.006,.163,.013],[.35,.43,.32,1],name='stem_support'+str(x))
    a.save(ROOT/'flower_tray.xml')
    (ROOT/'source.xml').unlink(missing_ok=True) # old recording copies are untouched
if __name__=='__main__':build()
