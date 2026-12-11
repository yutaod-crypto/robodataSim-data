"""Original lunchbox and food-waste assets, inspired by documented product photos."""
from pathlib import Path
import json
import xml.etree.ElementTree as E
import numpy as np
from custom_tasks.ordering_assets import vec, save, box
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'assets'
H=.85
BOX=np.array([-.14,.015,H])
BIN=np.array([-.11,.34,H])
PLATE=np.array([-.23,-.29,H])
SPONGE=np.array([-.34,.23,H+.007])
OPEN=1.90
SCRAPS=('sandwich_scrap','orange_peel_a','orange_peel_b','empty_milk_carton','cookie_scrap_a','cookie_scrap_b')
FRESH=('fresh_sandwich','fresh_fruit','milk_carton','snack_pack')
SECTORS={'fresh_sandwich':[-.065,.064,.014], 'fresh_fruit':[.088,.064,.014], 'milk_carton':[-.065,-.064,.014], 'snack_pack':[.088,-.064,.014]}

def doc(name):
    root=E.Element('mujoco',model=name);E.SubElement(root,'compiler',angle='radian')
    a=E.SubElement(root,'asset');o=E.SubElement(E.SubElement(root,'worldbody'),'body');b=E.SubElement(o,'body',name='object')
    for n,p in [('bottom_site',[0,0,0]),('top_site',[0,0,.15]),('horizontal_radius_site',[.18,0,0])]:
        E.SubElement(o,'site',name=n,pos=vec(p),size='.001',rgba='0 0 0 0')
    return root,a,b

def geom(b,name,kind,pos,size,color,mass=.005,visual=False,**kw):
    attrs=dict(name=name,type=kind,pos=vec(pos),size=vec(size),rgba=vec(color),group='1' if visual else '0',mass='0' if visual else str(mass),contype='0' if visual else '1',conaffinity='0' if visual else '1',friction='1 .005 .0001')
    attrs.update({k:str(v) for k,v in kw.items()});E.SubElement(b,'geom',attrs)
    if not visual:E.SubElement(b,'geom',{**attrs,'name':name+'_visual','group':'1','mass':'0','contype':'0','conaffinity':'0'})

def site(b,name,p):E.SubElement(b,'site',name=name,pos=vec(p),size='.002',rgba='0 0 0 0')

def mesh(a,b,name,verts,faces,color,mass=.02,visual=False):
    E.SubElement(a,'mesh',name=name,vertex=vec(np.asarray(verts).ravel()),face=' '.join(map(str,np.asarray(faces).ravel())))
    kw=dict(name=name,type='mesh',mesh=name,rgba=vec(color),group='1' if visual else '0',mass='0' if visual else str(mass),contype='0' if visual else '1',conaffinity='0' if visual else '1',friction='1.1 .005 .0001')
    E.SubElement(b,'geom',kw)
    if not visual:E.SubElement(b,'geom',{**kw,'name':name+'_visual','group':'1','mass':'0','contype':'0','conaffinity':'0'})

def prism(a,b,name,xy,z0,z1,color,mass=.02,visual=False):
    n=len(xy);v=[[*p,z] for z in (z0,z1) for p in xy];f=[]
    for i in range(n):j=(i+1)%n;f += [(i,j,n+j),(i,n+j,n+i)]
    for i in range(1,n-1):f += [(0,i+1,i),(n,n+i,n+i+1)]
    mesh(a,b,name,v,f,color,mass,visual)

def rounded_xy(w,d,r,n=7):
    pts=[]
    for x,y,angle in [(w/2-r,d/2-r,0),(-w/2+r,d/2-r,90),(-w/2+r,-d/2+r,180),(w/2-r,-d/2+r,270)]:
        pts.extend([x+r*np.cos(t),y+r*np.sin(t)] for t in np.deg2rad(np.linspace(angle,angle+90,n)))
    return np.asarray(pts)

def panel(a,b,name,w,d,z0,z1,color,r=.015,offset=(0,0),mass=.1):
    prism(a,b,name,rounded_xy(w,d,r)+offset,z0,z1,color,mass)

def ring(a,b,name,w,d,r,z0,z1,t,color,mass=.08):
    outer=rounded_xy(w,d,r);inner=rounded_xy(w-2*t,d-2*t,max(.002,r-t))
    for i in range(len(outer)):
        j=(i+1)%len(outer)
        prism(a,b,f'{name}_{i}',[outer[i],outer[j],inner[j],inner[i]],z0,z1,color,mass/len(outer))

def pores(b,name,xy,z,color,seed=1,count=28):
    rng=np.random.default_rng(seed)
    for i in range(count):
        x,y=rng.uniform(-xy,xy)
        geom(b,f'{name}_{i}','ellipsoid',[x,y,z],[rng.uniform(.0004,.0011),rng.uniform(.0003,.0008),.00012],color,visual=True)

def sandwich(a,b,prefix,scale=1.,bitten=False):
    # The removed far corner leaves an actual stepped bite in the compound solids.
    xy=rounded_xy(.062*scale,.052*scale,.010*scale)
    if bitten:
        xy=np.array([[-.025,-.021],[.023,-.021],[.023,.002],[.014,.002],[.014,.010],[.005,.010],[.005,.021],[-.025,.021]])
        # Concave outline decomposed into rectangular pieces for matching contacts.
        shapes=[np.array([[-.025,-.021],[.023,-.021],[.023,.002],[-.025,.002]]),np.array([[-.025,.002],[.014,.002],[.014,.010],[-.025,.010]]),np.array([[-.025,.010],[.005,.010],[.005,.021],[-.025,.021]])]
    else:shapes=[xy]
    layers=[(0,.003,[.53,.25,.075,1]),(.003,.009,[.94,.78,.48,1]),(.009,.012,[.37,.13,.08,1]),(.012,.014,[.30,.48,.07,1]),(.014,.021,[.96,.82,.54,1]),(.021,.024,[.69,.38,.12,1])]
    for j,(lo,hi,c) in enumerate(layers):
        for k,poly in enumerate(shapes):prism(a,b,f'{prefix}_{j}_{k}',poly,lo,hi,c,.008)
    # Inset crumb top, crust border, subtle toasted pores.
    for k,poly in enumerate(shapes):prism(a,b,f'crumb_{k}',poly*.91,.024,.0245,[.93,.78,.50,1],visual=True)
    for i in range(15):
        rng=np.random.default_rng(17+i);x,y=rng.uniform([-.020,-.016],[.002,.015])
        geom(b,f'toast_pore{i}','ellipsoid',[x,y,.0246],[.0009,.0006,.00015],[.68,.43,.19,1],visual=True)
    site(b,'grasp',[0,0,.015])

def build():
    ASSETS.mkdir(parents=True,exist_ok=True)
    teal=[.075,.47,.48,1];cream=[.94,.93,.84,1];dark=[.12,.18,.19,1]
    r,a,b=doc('lunchbox')
    panel(a,b,'operating_mat',.345,.305,0,.002,[.27,.35,.34,1],r=.025,mass=.2)
    panel(a,b,'base',.310,.270,.002,.010,teal,r=.024,mass=.4)
    panel(a,b,'liner_floor',.294,.254,.010,.013,cream,r=.019,mass=.08)
    # Solid primitive support with fast contact response prevents drop tunnelling.
    for g in b.findall('geom'):
        if g.get('name') in ('base','liner_floor'):g.set('contype','0');g.set('conaffinity','0')
    box(b,'liner_floor_support',(0,0,.0065),(.139,.119,.0065),cream,mass=.08,priority='1',solref='.004 1',solimp='.95 .99 .001')
    ring(a,b,'shell',.310,.270,.024,.009,.056,.006,teal)
    ring(a,b,'liner',.298,.258,.018,.013,.055,.003,cream)
    ring(a,b,'rim',.311,.271,.025,.055,.059,.007,[.12,.55,.54,1])
    # Low, rounded dividers: four functional sectors without deep finger slots.
    box(b,'divider_long',(0,0,.022),(.143,.0025,.009),cream,mass=.045)
    geom(b,'divider_long_bead','capsule',[0,0,.031],[.0025,.143],cream,.008,quat='.7071068 0 .7071068 0')
    box(b,'divider_cross',(.020,0,.022),(.0025,.121,.009),cream,mass=.04)
    geom(b,'divider_cross_bead','capsule',[.020,0,.031],[.0025,.121],cream,.008,quat='.7071068 .7071068 0 0')
    for y in [-.09,.09]:
        geom(b,'hinge_barrel'+str(y),'cylinder',[.165,y,.058],[.006,.020],dark,.008,visual=True,quat='.7071068 .7071068 0 0')
    lid=E.SubElement(b,'body',name='lid',pos='.165 0 .058')
    E.SubElement(lid,'joint',name='hinge',type='hinge',axis='0 1 0',range='0 1.90',damping='.045',frictionloss='.075')
    panel(a,lid,'lid_panel',.310,.270,.001,.009,teal,r=.024,offset=(-.165,0),mass=.10)
    for y in [-.09,.09]:box(lid,'hinge_ear'+str(y),(-.007,y,.006),(.009,.014,.004),teal,mass=.003)
    seal=E.SubElement(lid,'body',pos='-.165 0 0')
    ring(a,seal,'gasket',.283,.243,.020,-.002,.001,.0025,[.70,.82,.78,1],mass=.003)
    panel(a,seal,'inner_recess',.272,.232,0,.001,cream,r=.016,mass=.008)
    # Shallow molded panels echo the four-compartment liner in the inner lid.
    for ix,(xc,ww) in enumerate([(-.063,.145),(.086,.105)]):
        for iy,y in enumerate([-.061,.061]):
            pad=E.SubElement(seal,'body',pos=vec([xc,y,-.001]))
            ring(a,pad,f'liner_seal_{ix}_{iy}',ww,.107,.013,-.001,0,.0018,[.76,.83,.76,1],mass=.001)
    for y in [-.070,.070]:box(lid,'tab'+str(y),(-.322,y,.008),(.012,.013,.005),teal,mass=.004)
    for y in [-.022,.022]:box(lid,'handle_foot'+str(y),(-.323,y,.018),(.025,.005,.010),teal,mass=.003)
    box(lid,'handle',(-.345,0,.029),(.007,.027,.005),teal,mass=.004)
    site(lid,'lid_grasp',[-.345,0,.029]);site(b,'wipe_center',[-.065,.064,.013])
    # One small sauce smear in the accessible front compartment. Overlapping
    # ellipses give an irregular outline; metrics still measure their union area.
    # Keep the existing stain IDs so recorded appearance arrays remain compatible.
    for i in range(30):
        rng=np.random.default_rng(i+551)
        x,y=np.array([-.065,.064])+rng.uniform([-.004,-.002],[.004,.002])
        rad=rng.uniform(.003,.0055)
        geom(b,f'stain{i}','ellipsoid',[x,y,.0133],[rad,rad*.72,.00015],[.52,.16,.045,.88],visual=True)
    save(r,ASSETS/'lunchbox.xml')

    r,a,b=doc('trash_can')
    panel(a,b,'base',.144,.154,0,.025,[.19,.25,.24,1],r=.020,mass=.8)
    ring(a,b,'walls',.154,.164,.021,.009,.133,.006,[.30,.40,.36,1],mass=.5)
    ring(a,b,'rim',.164,.174,.024,.127,.139,.009,[.17,.23,.21,1],mass=.12)
    # Dark interior, continuous open cavity, handle folded against front.
    panel(a,b,'inside_floor',.137,.147,.025,.027,[.16,.20,.18,1],r=.015,mass=.02)
    # A primitive floor collider avoids thin mesh/mesh impact tunnelling. It sits
    # entirely within the visible solid bottom, not across the bin opening.
    for g in b.findall('geom'):
        if g.get('name') in ('base','inside_floor'):g.set('contype','0');g.set('conaffinity','0')
    box(b,'floor_support',(0,0,.0135),(.065,.070,.0135),[.16,.20,.18,1],mass=.05,priority='1',solref='.004 1',solimp='.95 .99 .001')
    for y in [-.083,.083]:geom(b,'handle_side'+str(y),'capsule',[-.080,y,.074],[.003,.035],dark,.01)
    geom(b,'handle_cross','capsule',[-.080,0,.039],[.003,.083],dark,.01,quat='.7071068 .7071068 0 0')
    # Held-open cosmetic lid: fixed with bin, not an additional manipulation step.
    lid=E.SubElement(b,'body',name='open_lid',pos='.077 0 .139',euler='0 1.95 0')
    panel(a,lid,'lid',.157,.167,0,.005,[.24,.32,.28,1],r=.021,offset=(-.077,0),mass=.05)
    site(b,'drop',[0,0,.215]);save(r,ASSETS/'trash_can.xml')

    r,a,b=doc('fresh_plate');panel(a,b,'plate_base',.235,.235,0,.006,[.94,.92,.85,1],r=.040,mass=.25)
    for g in b.findall('geom'):
        if g.get('name')=='plate_base':g.set('contype','0');g.set('conaffinity','0')
    box(b,'floor_support',(0,0,.003),(.105,.105,.003),[.94,.92,.85,1],mass=.05,priority='1',solref='.004 1',solimp='.95 .99 .001')
    ring(a,b,'plate_lip',.235,.235,.040,.006,.014,.008,cream,mass=.03);save(r,ASSETS/'fresh_plate.xml')
    r,a,b=doc('sponge_tray');panel(a,b,'tray',.080,.068,0,.004,[.43,.58,.54,1],r=.012)
    for y in [-.024,-.012,0,.012,.024]:box(b,'rib'+str(y),(0,y,.005),(.032,.0015,.001),[.62,.73,.66,1],mass=.001)
    save(r,ASSETS/'sponge_tray.xml')
    r,a,b=doc('sponge');panel(a,b,'foam',.055,.040,.004,.025,[.91,.72,.22,1],r=.005,mass=.025)
    panel(a,b,'scrubber',.055,.040,0,.004,[.13,.30,.18,1],r=.005,mass=.008)
    pores(b,'pore',np.array([.022,.015]),.0252,[.61,.43,.09,1],count=55)
    site(b,'grasp',[0,0,.017]);save(r,ASSETS/'sponge.xml')

    for name,bitten in [('sandwich_scrap',True),('fresh_sandwich',False)]:
        r,a,b=doc(name);sandwich(a,b,"layer",bitten=bitten);save(r,ASSETS/(name+'.xml'))
    r,a,b=doc('fresh_fruit')
    # Mandarin silhouette with a real flattened supporting face; 16 facets grip reliably.
    n=16;levels=[(0,.014),(.003,.021),(.009,.026),(.0195,.025),(.0285,.017),(.03075,.008)];v=[]
    for z,rad in levels:v.extend([rad*np.cos(t),rad*np.sin(t),z] for t in np.arange(n)*2*np.pi/n)
    f=[]
    for j in range(len(levels)-1):
        for i in range(n):k=j*n+i;l=j*n+(i+1)%n;f += [(k,l,l+n),(k,l+n,k+n)]
    for i in range(1,n-1):f += [(0,i+1,i),((len(levels)-1)*n,(len(levels)-1)*n+i,(len(levels)-1)*n+i+1)]
    mesh(a,b,'mandarin',v,f,[.96,.42,.045,1],mass=.065)
    geom(b,'stem','cylinder',[0,0,.031],[.004,.001],[.28,.37,.08,1],visual=True)
    geom(b,'leaf','ellipsoid',[.008,0,.032],[.009,.003,.0005],[.25,.45,.07,1],visual=True)
    rng=np.random.default_rng(97)
    for i in range(65):
        theta=rng.uniform(0,2*np.pi);z=rng.uniform(.006,.026);rad=np.interp(z,*zip(*levels))-.00005
        geom(b,f'peel_pore{i}','sphere',[rad*np.cos(theta),rad*np.sin(theta),z],[.00045],[.78,.31,.025,1],visual=True)
    site(b,'grasp',[0,0,.018]);save(r,ASSETS/'fresh_fruit.xml')
    r,a,b=doc('milk_carton')
    panel(a,b,'carton',.084,.037,0,.035,[.95,.96,.90,1],r=.003,mass=.10)
    box(b,'blue_band',(0,0,.0353),(.040,.018,.0003),[.20,.46,.65,1],contype='0',conaffinity='0')
    # Label is an original procedural print, not copied from a brand.
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new('RGB',(512,256),'#edf5ef');draw=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',64)
    draw.rounded_rectangle((8,8,504,248),radius=20,outline='#35769b',width=12)
    draw.text((256,90),'MILK',font=font,anchor='mm',fill='#275676')
    draw.text((256,177),'200 ml',font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',38),anchor='mm',fill='#275676')
    im.save(ASSETS/'milk_label.png')
    E.SubElement(a,'texture',name='milk_print',type='2d',file=str(ASSETS/'milk_label.png'))
    E.SubElement(a,'material',name='milk_print',texture='milk_print',texrepeat='1 1',specular='.1')
    box(b,'printed_top',(0,0,.036),(.038,.015,.0002),material='milk_print',contype='0',conaffinity='0')
    # Folded end and pull tab retain carton identity without loose packaging.
    for x in [-.043,.043]:box(b,'end_fold'+str(x),(x,0,.018),(.0015,.016,.014),[.22,.49,.64,1],mass=.002)
    geom(b,'cap','cylinder',[.026,0,.038],[.005,.002],[.92,.94,.90,1],.002)
    site(b,'grasp',[0,0,.022]);save(r,ASSETS/'milk_carton.xml')
    r,a,b=doc('snack_pack')
    panel(a,b,'clear_sleeve',.064,.043,0,.020,[.85,.90,.86,.22],r=.005,mass=.045)
    for k in range(3):
        panel(a,b,'cracker'+str(k),.055,.034,.002+k*.005,.006+k*.005,[.75,.49,.20,1],r=.004,mass=.002)
    for i in range(3):
        for j in range(3):geom(b,f'hole{i}{j}','cylinder',[-.018+i*.018,-.009+j*.009,.0165],[.0012,.0003],[.45,.27,.09,1],visual=True)
    for x in [-.031,.031]:box(b,'seal'+str(x),(x,0,.011),(.003,.021,.010),[.70,.76,.69,.6],mass=.001)
    box(b,'paper_band',(0,0,.021),(.007,.022,.0004),[.68,.22,.12,1],contype='0',conaffinity='0')
    site(b,'grasp',[0,0,.014]);save(r,ASSETS/'snack_pack.xml')
    # Two independent, torn peel strips. Curved segments are compound solids,
    # leaving space under the curled ends instead of a whole orange-shaped shell.
    for name,scale in [('orange_peel_a',1.),('orange_peel_b',.88)]:
        r,a,b=doc(name)
        # Broad raised fold gives the finger pads opposing faces above the floor.
        # It is still a single torn strip, not a handle or a whole peel shell.
        xs=np.array([-.024,-.016,-.007,.007,.016,.024])*scale
        widths=np.array([.012,.012,.012,.011,.009,.004])*scale
        heights=np.array([.017,.017,.002,0,.006,.012])*scale
        faces=[(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),(2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)]
        for i in range(len(xs)-1):
            lower=[[xs[j],sign*widths[j],heights[j]] for j in [i,i+1] for sign in [-1,1]]
            upper=[[x,y,z+.008] for x,y,z in lower]
            mesh(a,b,'rind'+str(i),lower+upper,faces,[.97,.40,.025,1],mass=.002)
            pith=[[x,y*.88,z+.0081] for x,y,z in lower]+[[x,y*.88,z+.0085] for x,y,z in lower]
            mesh(a,b,'pith'+str(i),pith,faces,[.97,.87,.65,1],visual=True)
        # Fingers pinch the raised fold near one end, rather than the thin floor contact.
        site(b,'grasp',[-.019*scale,0,.017*scale+.005]);save(r,ASSETS/(name+'.xml'))

    # Flattened carton with an actual open end. No collider spans that opening.
    r,a,b=doc('empty_milk_carton')
    panel(a,b,'bottom',.066,.034,0,.003,[.95,.96,.90,1],r=.002,mass=.012)
    for y in [-.016,.016]:box(b,'side'+str(y),(0,y,.011),(.033,.001,.011),[.22,.49,.64,1],mass=.004)
    box(b,'closed_end',(-.032,0,.011),(.001,.016,.011),[.22,.49,.64,1],mass=.003)
    # Slanted top and crease convey the emptied, partly compressed carton.
    top=E.SubElement(b,'body',pos='-.004 0 .021',euler='0 .07 0')
    box(top,'top',(0,0,0),(.029,.016,.001),[.94,.95,.88,1],mass=.006)
    E.SubElement(a,'texture',name='used_print',type='2d',file=str(ASSETS/'milk_label.png'))
    E.SubElement(a,'material',name='used_print',texture='used_print',texrepeat='1 1')
    box(top,'label',(-.002,0,.0012),(.025,.014,.0001),material='used_print',contype='0',conaffinity='0')
    flap=E.SubElement(b,'body',pos='.026 0 .020',euler='0 -.65 0')
    box(flap,'opened_flap',(.007,0,0),(.009,.015,.001),[.89,.93,.88,1],mass=.002)
    site(b,'grasp',[-.005,0,.014]);save(r,ASSETS/'empty_milk_carton.xml')

    # Bare, independently movable cookie remnants; no film, wrapper or package.
    for name,scale in [('cookie_scrap_a',1.),('cookie_scrap_b',.85)]:
        r,a,b=doc(name)
        poly=np.array([[-.021,-.014],[.012,-.014],[.021,-.005],[.016,.005],[.006,.004],[.003,.014],[-.021,.014],[-.021,.004]])*scale
        # Convex pieces keep the broken-edge notch visible and physically open.
        polys=[poly[[0,1,2,3,4,7]],poly[[7,4,5,6]]]
        for i,xy in enumerate(polys):
            prism(a,b,'baked_edge'+str(i),xy,0,.020,[.65,.36,.12,1],mass=.008)
            prism(a,b,'crumb_face'+str(i),xy*.94,.020,.0205,[.87,.65,.34,1],visual=True)
        for i,(x,y) in enumerate([(-.011,-.005),(.002,-.007),(-.008,.006)]):
            geom(b,'pore'+str(i),'cylinder',[x*scale,y*scale,.0206],[.0012,.0002],[.48,.29,.11,1],visual=True)
        site(b,'grasp',[-.008*scale,0,.018]);save(r,ASSETS/(name+'.xml'))
    parts={'lunchbox':dict(fixed=True,initial=BOX.tolist()),'trash_can':dict(fixed=True,initial=BIN.tolist()),'fresh_plate':dict(fixed=True,initial=PLATE.tolist()),'sponge_tray':dict(fixed=True,initial=(SPONGE-[0,0,.007]).tolist())}
    for n,p in [('sponge',SPONGE),('fresh_sandwich',PLATE+[-.054,.050,.008]),('fresh_fruit',PLATE+[.055,.050,.008]),('milk_carton',PLATE+[-.050,-.050,.008]),('snack_pack',PLATE+[.055,-.050,.008])]+[(n,BOX+np.asarray(p)) for n,p in {'sandwich_scrap':SECTORS['fresh_sandwich'],'empty_milk_carton':SECTORS['milk_carton'],'orange_peel_a':[.073,.040,.014],'orange_peel_b':[.080,.083,.014],'cookie_scrap_a':[.053,-.064,.014],'cookie_scrap_b':[.110,-.064,.014]}.items()]:
        parts[n]=dict(initial=p.tolist(),xy_jitter=[.004,.003],yaw_jitter=.12)
    design=dict(version='lunchbox_cleanup_design_v6',title='Inspect, clean and repack a lunchbox',instruction='Discard the leftovers and used packaging already in the lunchbox. Wipe any visible sauce stains, then pack the sandwich, mandarin, milk carton and cracker packet in their compartments and close the lid.',parts=parts,stages=[])
    (ASSETS/'design.json').write_text(json.dumps(design,indent=2)+'\n')

if __name__=='__main__':build()
