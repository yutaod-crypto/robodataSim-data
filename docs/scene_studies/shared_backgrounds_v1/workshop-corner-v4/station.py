import copy
for nm,f,repeat in [('aged','wood_table_worn','1 1'),('drawerwood','wood_cabinet_worn_long','1 1'),('rough','rough_wood','1 1'),('mat','rubber_tiles','1 1')]:
 Image.open(p/'assets'/(f+'.jpg')).save(p/'assets'/(f+'.png'))
 E.SubElement(a,'texture',name=nm,type='2d',file='assets/'+f+'.png')
 E.SubElement(a,'material',name='wc_'+nm,texture=nm,texuniform='false',texrepeat=repeat,specular='.09',shininess='.24')
for g in w.findall('geom'):
 n=g.get('name')
 if n.startswith('shop_drawer'):g.set('material','wc_drawerwood')
 if n.startswith('shop_board') or n=='shop_counter':g.set('material','wc_rough')
 if n=='task_worktop_top':g.set('material','wc_aged')
# Station coordinates rotate as one rigid assembly
station=E.SubElement(w,'body',name='workcell',pos='0 -.08 0',euler='0 0 1.5707963267948966')
for g in list(w):
 if g.get('name','').startswith(('task_worktop','robot_','pedestal_','robot0_base','task_camera','side_camera')):
  w.remove(g);station.append(g)
def tin(i,x,y,z,name,rot):
 b=E.SubElement(w,'body',name=name,pos=v((x,y,z)),euler=v((0,0,rot)))
 for g in list(w.findall('geom')):
  n=g.get('name','').removeprefix('shop_')
  if not n.startswith('finish'+str(i)):continue
  d=copy.deepcopy(g);d.set('name',name+n)
  for key in ['pos','fromto']:
   if key in d.attrib:
    t=np.fromstring(d.get(key),sep=' ').reshape(-1,3)-[-1.92+i*.116,1.535+[0,.012,-.014][i%3],2.176];d.set(key,v(t.flatten()))
  if n=='finish'+str(i):d.set('contype','1');d.set('conaffinity','1')
  b.append(d)
tin(2,-1.545,1.118,.94,'stain',.27);tin(1,-1.398,1.124,.94,'wax',.38)
tin(4,-1.965,1.16,.94,'varnish',.36);tin(0,-1.827,1.139,.94,'oil',-.18)
tin(6,1.428,1.115,.936,'red',-.28)
# Used brush with bristle bundles, crimped ferrule and shaped timber handle
def tool(n,x,y,z,angle):
 global w
 parent=w;w=E.SubElement(parent,'body',name=n,pos=v([x,y,z]),euler=v([0,0,angle]));return parent
w0=tool('brush',-1.16,1.116,.94,1.47)
C('shaft_b',0,0,.011,0,-.124,.011,.022,'pine',True)
C('flare_b',0,-.119,.011,0,-.14,.011,.019,'walnut')
B('ferrule',0,.017,.01,.062,.046,.02,'alloy',True)
for j in range(3):B('crimp'+str(j),0,.002+.005*j,.0204,.061,.0017,.001,'iron')
for j in [-1,1]:C('pin'+str(j),j*.021,.024,.02,j*.021,.024,.0215,.004,'iron')
rng=np.random.default_rng(31)
for j in range(31):
 B('hair'+str(j),-.029+j*.00194,.068,.009,.00195,.057+rng.uniform(0,.005),.017+rng.uniform(-.001,.001),'walnut' if j%5 else 'rough')
w=w0
B('rubber_pad',-.182,1.318,.942,.27,.475,.004,'mat',True)
w0=tool('driver',-.188,1.173,.944,.125)
for j,(y1,y2,dia,mat) in enumerate([(0,.014,.028,'scarlet'),(.014,.098,.031,'coal'),(.098,.11,.035,'scarlet'),(.11,.123,.018,'iron'),(.123,.249,.007,'alloy')]):
 C('driver'+str(j),0,y1,.0175,0,y2,.0175,dia,mat,j==1)
for i in range(7):C('ribs'+str(i),0,.023+i*.01,.0175,0,.026+i*.01,.0175,.032,'iron')
B('tip',0,.255,.0175,.007,.012,.002,'coal')
w=w0
w0=tool('rule',-.182,1.481,.944,.065)
B('blade_rule',0,0,.002,.228,.024,.004,'alloy',True)
for j in range(111):B('mark'+str(j),-.11+j*.002,-.008,.0042,.0006,.008 if j%5==0 else .004,.0004,'coal')
B('square_stock',.101,-.052,.006,.024,.143,.012,'walnut',True)
for j in range(3):C('stud'+str(j),.101,-.105+j*.046,.012,.101,-.105+j*.046,.013,.006,'gold')
w=w0
for i in range(3):
 x=-.25+i*.035
 C('washer'+str(i),x,1.12,.944,x,1.12,.947,.022,'alloy')
 C('recess'+str(i),x,1.12,.947,x,1.12,.9472,.009,'coal')
# front edge, recessed hardware and two aprons
B('front_lip',0,-.538,.814,1.001,.016,.048,'rough')
for i in range(5):
 x=-.46+i*.23;C('sunk'+str(i),x,-.546,.814,x,-.548,.814,.011,'iron')
cam('overview',(1.94,-3.33,2.12),(-.1,.53,1.19),40)
cam('bench',(.96,-1.05,1.99),(0,.264,.849),40)
cam('brush_detail',(-1.31,.39,1.416),(-1.51,1.142,1.004),43)
cam('driver_detail',(.098,.789,1.512),(-.182,1.31,.945),43)
