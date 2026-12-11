"""Original compact-fridge assets inspired by manufacturer photos; metre units."""
from pathlib import Path
import json
import xml.etree.ElementTree as E
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from custom_tasks.ordering_assets import box, vec, save

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/'assets'
HEIGHT_OFFSET = .06
TABLE_HEIGHT = .80 + HEIGHT_OFFSET
ORIGIN = np.array([.070, .14, TABLE_HEIGHT])
SHELF = .220
LOWER = .075
OPEN = -2.10
GROCERY = ('milk', 'juice', 'yogurt')

def geom(b,name,kind,pos,size,rgba,mass=.01,**kw):
    a=dict(name=name,type=kind,pos=vec(pos),size=vec(size),rgba=vec(rgba),
           mass=str(mass),group='0',friction='.9 .005 .0001',**{k:str(v) for k,v in kw.items()})
    E.SubElement(b,'geom',a)
    E.SubElement(b,'geom',{**a,'name':name+'_visual','contype':'0','conaffinity':'0','mass':'0','group':'1'})

def doc(name):
    root=E.Element('mujoco',model=name); E.SubElement(root,'compiler',angle='radian')
    a=E.SubElement(root,'asset')
    wb=E.SubElement(root,'worldbody'); outer=E.SubElement(wb,'body'); b=E.SubElement(outer,'body',name='object')
    for n,p in [('bottom_site',(0,0,0)),('top_site',(0,0,.34)),('horizontal_radius_site',(.20,0,0))]:
        E.SubElement(outer,'site',name=n,pos=vec(p),size='.001',rgba='0 0 0 0')
    return root,a,b

def site(b,n,p): E.SubElement(b,'site',name=n,pos=vec(p),size='.003',rgba='0 0 0 0')

def label_texture(name,bg,title,subtitle):
    im=Image.new('RGB',(384,512),bg); d=ImageDraw.Draw(im)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    d.rounded_rectangle((18,20,366,492),radius=24,fill='#faf6e8')
    d.rectangle((18,20,366,112),fill=bg)
    d.text((192,60),title,anchor='mm',fill='white',font=ImageFont.truetype(font,44))
    if name=='juice':
        d.ellipse((80,155,304,379),fill='#ed9c30',outline='#cc7017',width=8)
        for t in np.linspace(0,2*np.pi,9):
            d.line((192,267,192+92*np.cos(t),267+92*np.sin(t)),fill='#fff1bb',width=5)
        d.ellipse((180,255,204,279),fill='#fff1bb')
    elif name=='milk':
        d.rounded_rectangle((108,178,276,354),radius=28,fill='#bcdfe9')
        d.polygon([(108,185),(149,144),(235,144),(276,185)],fill='#427d99')
        d.ellipse((140,232,244,318),fill='white')
    else:
        d.ellipse((70,198,314,346),fill='#77a14b');d.ellipse((105,179,280,320),fill='#e5ead5')
        d.ellipse((126,202,265,286),fill='white')
    d.text((192,431),subtitle,anchor='mm',fill='#354c51',font=ImageFont.truetype(font,25))
    im.save(ASSETS/(name+'_label.png'))

def front_label(asset,b,name,width,height,z,x):
    E.SubElement(asset,'texture',name='label',type='2d',file=str(ASSETS/(name+'_label.png')))
    E.SubElement(asset,'material',name='label',texture='label',texrepeat='1 1',specular='.15')
    # Local image +X points world -Y; image +Y points world +Z; front normal is -X.
    E.SubElement(b,'geom',name='printed_label',type='box',pos=vec([x,0,z]),
                 size=vec([width/2,height/2,.00015]),quat='.5 .5 -.5 -.5',
                 material='label',contype='0',conaffinity='0',group='1',mass='0')

def profile(asset,b,name,levels,color,mass):
    n=16; vertices=[]
    for z,r in levels:
        vertices.extend((r*np.cos(t),r*np.sin(t),z) for t in np.arange(n)*2*np.pi/n)
    faces=[]
    for j in range(len(levels)-1):
        for i in range(n):
            k=j*n+i; k1=j*n+(i+1)%n
            faces.extend([(k,k1,k1+n),(k,k1+n,k+n)])
    for i in range(1,n-1): faces.extend([(0,i+1,i),((len(levels)-1)*n,(len(levels)-1)*n+i,(len(levels)-1)*n+i+1)])
    E.SubElement(asset,'mesh',name=name,vertex=vec(np.array(vertices).ravel()),face=' '.join(map(str,np.array(faces).ravel())))
    for group in (0,1):
        E.SubElement(b,'geom',name=name+('_visual' if group else ''),type='mesh',mesh=name,rgba=vec(color),
                     mass=str(mass if group==0 else 0),group=str(group),contype=str(1-group),conaffinity=str(1-group),friction='1 .005 .0001')

def build():
    ASSETS.mkdir(parents=True,exist_ok=True)
    cream=[.91,.94,.91,1];white=[.97,.975,.94,1];steel=[.43,.50,.51,1];dark=[.22,.30,.30,1]
    r,a,b=doc('fridge')
    # Slim enamel panels, softly rounded front trim and a recessed cream liner.
    for y in (-.202,.202):
        box(b,'side_'+str(y),(0,y,.248),(.130,.010,.216),cream,mass=1.)
        box(b,'liner_'+str(y),(-.004,y-np.sign(y)*.012,.250),(.120,.002,.204),white,mass=.1)
        geom(b,'front_bead'+str(y),'capsule',(-.13,y,.248),(.007,.209),cream,.05)
    box(b,'back',(.121,0,.248),(.010,.192,.216),cream,mass=1.)
    box(b,'roof',(0,0,.458),(.130,.212,.009),cream,mass=.7)
    box(b,'plinth',(0,0,.042),(.130,.212,.011),cream,mass=.7)
    box(b,'bottom_liner',(-.006,0,.061),(.120,.190,.008),white,mass=.2)
    for x in (-.09,.09):
        for y in (-.17,.17):geom(b,'foot'+str(x)+str(y),'cylinder',(x,y,.016),(.013,.016),dark,.05)
    # Open-front support ledges. The shelf is a separate free rigid body.
    for y in (-.160,.160):
        box(b,'shelf_ledge'+str(y),(-.015,y,SHELF-.011),(.112,.030,.005),white,mass=.035)
        box(b,'shelf_side_guide'+str(y),(-.010,y+np.sign(y)*.013,SHELF-.008),(.107,.003,.002),white,mass=.025)
    box(b,'shelf_backstop',(.113,0,SHELF-.008),(.004,.177,.002),white,mass=.03)
    box(b,'cooling_box',(.070,.075,.421),(.030,.077,.023),white,mass=.2)
    geom(b,'thermostat','cylinder',(.083,-.125,.404),(.012,.004),steel,.02,quat='0.70710678 0 0.70710678 0')
    box(b,'light',(.052,-.187,.385),(.032,.002,.006),[1,.94,.70,1],mass=.01)
    # Mounts above/below the moving panel, outside its swept volume.
    for z in (.020,.480):box(b,'hinge_mount'+str(z),(-.142,.200,z),(.020,.009,.006),steel,mass=.025)
    door=E.SubElement(b,'body',name='door',pos='-.160 .217 .042')
    E.SubElement(door,'joint',name='door_hinge',type='hinge',axis='0 0 1',range='-2.25 .015',damping='.06',frictionloss='.035')
    box(door,'door_panel',(-.007,-.212,.205),(.010,.208,.214),cream,mass=.43)
    box(door,'door_liner',(.005,-.212,.205),(.003,.191,.195),white,mass=.05)
    for y in (-.404,-.020):
        geom(door,'door_edge'+str(y),'capsule',(-.007,y,.205),(.006,.207),cream,.012)
        box(door,'gasket_v'+str(y),(.011,y,.205),(.0025,.0025,.194),[.58,.65,.62,1],mass=.008)
    for z in (.012,.398):box(door,'gasket_h'+str(z),(.011,-.212,z),(.0025,.190,.0025),[.58,.65,.62,1],mass=.008)
    # Slim empty molded pockets; no projections into the shelf/drawer envelope.
    for z in (.335,):
        box(door,'pocket_base'+str(z),(.021,-.212,z),(.010,.156,.002),white,mass=.015)
        box(door,'pocket_guard'+str(z),(.032,-.212,z+.017),(.002,.156,.016),[.78,.88,.85,.50],mass=.015)
    # Horizontal metal bar: reachable grip nearer the hinge reduces the hand's arc.
    for y in (-.075,-.295):box(door,'handle_mount'+str(y),(-.060,y,.275),(.043,.006,.006),steel,mass=.012)
    box(door,'handle',(-.100,-.185,.275),(.009,.110,.009),steel,mass=.035)
    site(door,'handle_grasp',[-.100,-.155,.275])
    drawer=E.SubElement(b,'body',name='drawer',pos=vec([0,0,LOWER]))
    E.SubElement(drawer,'joint',name='drawer_slide',type='slide',axis='-1 0 0',range='0 .15',damping='1.2',frictionloss='.35')
    box(drawer,'drawer_floor',(-.011,0,0),(.112,.177,.003),[.75,.87,.85,.75],mass=.18)
    # Low retaining lip: 20 mm above the 3 mm floor surface. The handle
    # mounts overlap the front by 2 mm and remain at the reachable grip height.
    for y in (-.177,.177):box(drawer,'drawer_side'+str(y),(-.011,y,.011),(.112,.003,.012),[.79,.90,.87,.42],mass=.015)
    box(drawer,'drawer_back',(.101,0,.011),(.003,.177,.012),[.79,.90,.87,.42],mass=.015)
    box(drawer,'drawer_front',(-.126,0,.011),(.004,.180,.012),[.85,.94,.90,.70],mass=.025)
    for y in (-.016,.016):box(drawer,'drawer_handle_mount'+str(y),(-.139,y,.026),(.012,.004,.005),steel,mass=.01)
    box(drawer,'drawer_handle',(-.151,0,.026),(.007,.022,.007),steel,mass=.025)
    site(drawer,'drawer_grasp',[-.151,0,.026])
    save(r,ASSETS/'fridge.xml')

    r,a,b=doc('shelf')
    box(b,'glass',(-.014,0,.003),(.101,.155,.003),[.67,.86,.84,.58],mass=.20)
    for y in (-.160,.160):box(b,'side_frame'+str(y),(-.014,y,.003),(.106,.005,.003),white,mass=.015)
    for x in (-.119,.091):box(b,'end_frame'+str(x),(x,0,.003),(.005,.165,.003),white,mass=.015)
    # Short front grip is joined to the shelf frame by two supports, not floating.
    for y in (-.016,.016):box(b,'grip_support'+str(y),(-.100,y,.019),(.006,.004,.016),white,mass=.006)
    box(b,'front_grip',(-.100,0,.035),(.018,.020,.014),white,mass=.02)
    for g in b.findall('geom'):
        if g.get('name')=='front_grip':g.set('friction','2 .025 .0003');g.set('condim','4')
    site(b,'grasp',[-.100,0,.035]);save(r,ASSETS/'shelf.xml')

    r,a,b=doc('cleaning_pad')
    box(b,'raised_pad',(0,0,.1575),(.117,.190,.0175),[.35,.54,.55,1],mass=.5)
    for y in np.arange(-.17,.18,.02):box(b,'drain_rib'+str(round(y,2)),(0,y,.176),(.112,.002,.001),[.58,.73,.71,1],mass=.003)
    for x in (-.09,.09):
        for y in (-.16,.16):box(b,'foot'+str(x)+str(y),(x,y,.07),(.012,.012,.07),[.25,.32,.31,1],mass=.04)
    save(r,ASSETS/'cleaning_pad.xml')

    for name,bg,title,sub in [('milk','#386d9b','MILK','FRESH MILK'),('juice','#d98325','JUICE','ORANGE'),('yogurt','#66934b','YOGURT','PLAIN')]:
        label_texture(name,bg,title,sub)
        r,a,b=doc(name)
        if name=='milk':
            box(b,'carton',(0,0,.044),(.022,.022,.044),white,mass=.11)
            # Gable roof retains the familiar carton silhouette.
            E.SubElement(a,'mesh',name='gable',vertex='-.022 -.022 .088 -.022 .022 .088 .022 -.022 .088 .022 .022 .088 0 -.022 .106 0 .022 .106',face='0 2 4 1 5 3 0 1 3 0 3 2 0 4 5 0 5 1 2 3 5 2 5 4')
            for group in (0,1):E.SubElement(b,'geom',name='gable'+str(group),type='mesh',mesh='gable',rgba='.31 .53 .68 1',group=str(group),contype=str(1-group),conaffinity=str(1-group),mass=str(.015 if group==0 else 0))
            box(b,'fold',(0,0,.107),(.002,.022,.003),white,mass=.003)
            front_label(a,b,name,.039,.075,.044,-.0223);grasp=.05
        elif name=='juice':
            profile(a,b,'bottle',[(0,.021),(.005,.025),(.072,.025),(.087,.013),(.101,.012)], [.96,.64,.16,1],.12)
            geom(b,'cap','cylinder',(0,0,.103),(.014,.006),white,.012)
            front_label(a,b,name,.034,.058,.043,-.0252);grasp=.048
        else:
            profile(a,b,'tub',[(0,.025),(.061,.030)],white,.065)
            geom(b,'lid','cylinder',(0,0,.064),(.032,.003),[.44,.64,.32,1],.01)
            front_label(a,b,name,.034,.044,.034,-.0295);grasp=.039
        site(b,'grasp',[0,0,grasp]);save(r,ASSETS/(name+'.xml'))

    r,a,b=doc('tray')
    for y in (-.12,.12):box(b,'support'+str(y),(0,y,-.04),(.06,.012,.04),[.42,.58,.51,1],mass=.1)
    box(b,'base',(0,0,.004),(.075,.16,.004),[.66,.76,.70,1],mass=.4)
    for y in (-.16,.16):box(b,'end'+str(y),(0,y,.012),(.078,.004,.012),[.42,.58,.51,1],mass=.03)
    for x in (-.075,.075):box(b,'rim'+str(x),(x,0,.012),(.003,.16,.012),[.42,.58,.51,1],mass=.03)
    save(r,ASSETS/'tray.xml')
    r,a,b=doc('sponge')
    box(b,'foam',(0,0,.009),(.032,.024,.009),[.93,.72,.22,1],mass=.025)
    box(b,'scrub',(0,0,.002),(.032,.024,.002),[.20,.44,.34,1],mass=.005)
    box(b,'grip',(0,0,.032),(.012,.018,.014),[.34,.50,.45,1],mass=.015)
    site(b,'grasp',[0,0,.034]);save(r,ASSETS/'sponge.xml')
    parts={'fridge':dict(fixed=True,initial=ORIGIN.tolist()),'tray':dict(fixed=True,initial=[-.31,-.23,.88+HEIGHT_OFFSET]),
           'cleaning_pad':dict(fixed=True,initial=[-.08,-.38,TABLE_HEIGHT]),
           'shelf':dict(initial=(ORIGIN+[0,0,SHELF-.006]).tolist(),xy_jitter=[0,0],yaw_jitter=0)}
    for n,y in zip(GROCERY,[-.105,0,.105]):parts[n]=dict(initial=(ORIGIN+[0,y,SHELF+.001]).tolist(),xy_jitter=[0,0],yaw_jitter=0)
    parts['sponge']=dict(initial=[-.32,-.44,TABLE_HEIGHT+.001],xy_jitter=[.006,.008],yaw_jitter=.08)
    design=dict(version='v2_removable_shelf_drawer',title='Clear, remove, clean and restore a compact fridge',instruction='Remember which groceries are on the shelf and in the drawer. Clear them, remove and clean the shelf, put it back, and return every grocery to its original place.',parts=parts,stages=[],reference='https://www.ikea.com/us/en/p/tillreda-refrigerator-freestanding-white-20497023/')
    (ASSETS/'design.json').write_text(json.dumps(design,indent=2)+'\n')

if __name__=='__main__':build()
