"""Bare pizza bases, a clear cheddar pourer, sauce jug and brush."""
from pathlib import Path
import json
import numpy as np
from custom_tasks.allocation_assets import Asset
ROOT=Path(__file__).resolve().parent
RADII={'small':.072,'large':.102}

def build():
    for kind,r in RADII.items():
        a=Asset('pizza_'+kind)
        a.geom('cylinder',[0,0,.003],[r+.008,.003],[.36,.23,.12,1],name='board')
        a.geom('cylinder',[0,0,.010],[r,.005],[.78,.51,.24,1],name='dough')
        a.geom('cylinder',[0,0,.0155],[r-.008,.0015],[.91,.76,.49,1],name='surface')
        for j,t in enumerate(np.linspace(0,2*np.pi,96,endpoint=False)):
            a.geom('ellipsoid',[(r-.004)*np.cos(t),(r-.004)*np.sin(t),.016],[.007,.009,.006],[.86+.02*np.sin(j/3),.59,.29,1],collision=False,euler=[0,0,t])
        a.save(ROOT/('pizza_'+kind+'.xml'))
    # Small unbranded dry-food pourer: clear walls, open front spout, flat grip.
    a=Asset('cheese')
    glass=[.76,.92,.96,.16];rim=[.86,.90,.87,1]
    a.geom('box',[0,0,.004],[.034,.026,.004],glass,name='floor',mass='.035')
    for x in [-.034,.034]:a.geom('box',[x,0,.062],[.002,.026,.058],glass,name='wall_x'+str(x),mass='.018')
    for y in [-.026,.026]:a.geom('box',[0,y,.062],[.034,.002,.058],glass,name='wall_y'+str(y),mass='.018')
    for x in [-.033,.033]:
        for y in [-.025,.025]:a.geom('capsule',[x,y,.062],[.0025,.058],[.73,.88,.92,.35],collision=False)
    a.geom('box',[-.011,0,.122],[.023,.029,.004],rim,name='lid',mass='.012')
    # Fixed-open dispensing aperture, 28 mm across for 18 mm cheese flakes.
    a.geom('box',[.039,0,.119],[.012,.016,.002],rim,name='spout_floor',mass='.006')
    for y in [-.018,.018]:a.geom('box',[.039,y,.123],[.012,.002,.006],rim,name='spout_side'+str(y),mass='.003')
    for y in [-.028,.028]:a.geom('box',[-.007,y,.101],[.020,.002,.014],[.37,.52,.54,.8],name='grip'+str(y),mass='.004',friction='2.5 .015 .006',condim='6')
    # Raised rear lid tab is cosmetic, not an extra manipulation stage.
    a.geom('box',[-.026,0,.132],[.008,.016,.006],rim,collision=False)
    a.save(ROOT/'cheese.xml')
    a=Asset('sauce')
    a.geom('cylinder',[0,0,.004],[.028,.004],[.81,.85,.84,1],name='floor',mass='.04')
    a.ring([0,0],.027,.008,.096,[.74,.85,.85,.35],wall=.004,n=24)
    for y in [-.027,.027]:
        a.geom('box',[0,y,.055],[.016,.003,.022],[.66,.76,.76,.5],name='grip_'+str(y),mass='.005',friction='2.5 .015 .006',condim='6')
    a.geom('box',[.032,0,.102],[.012,.012,.003],[.79,.85,.85,1],name='spout',mass='.008')
    a.geom('cylinder',[0,0,.009],[.023,.001],[.66,.10,.045,.95],name='liquid',collision=False)
    a.save(ROOT/'sauce.xml')
    a=Asset('brush')
    a.geom('box',[0,0,.006],[.025,.019,.006],[.25,.18,.10,1],name='bristles',mass='.018',friction='.08 .001 .0001',solref='.03 1')
    for j in range(9):a.geom('box',[-.023+j*.0057,0,.009],[.001,.019,.006],[.36,.25,.13,1],collision=False)
    a.geom('box',[0,0,.020],[.024,.018,.006],[.64,.67,.68,1],name='ferrule',mass='.012')
    a.geom('box',[0,0,.068],[.014,.012,.043],[.62,.37,.16,1],name='handle',mass='.025',friction='2.0 .01 .006',condim='6')
    a.save(ROOT/'brush.xml')
    (ROOT/'geometry.json').write_text(json.dumps(dict(version='pizza-v5-cheddar-pourer',radii=RADII,film_cell_m=.010,surface_z=.017,sauce_reserve_factor=1.50,cheese_g_per_cm2=.035,cheese_shred_g=.25,cheese_reserve_factor=1.20,cheese_mouth=[.047,0,.125],cheese_grasp=[-.007,0,.101],cheese_flake_halfsize=[.009,.005,.0007],cheese_flow_g_s=1.5),indent=2))
    for old in ['cheese_bowl.xml','scoop.xml','pepper.xml','mozzarella.xml','source.xml','pepperoni.xml','mushroom.xml','bin_pepperoni.xml','bin_mushroom.xml']:
        (ROOT/old).unlink(missing_ok=True) # old episode copies remain frozen under sources/assets
if __name__=='__main__':build()
