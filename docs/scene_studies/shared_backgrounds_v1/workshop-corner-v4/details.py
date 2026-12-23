from PIL import ImageDraw,ImageFont
dpath=p/'assets'/'details';dpath.mkdir(exist_ok=True)
def txt(d,x,y,s,size,color):
 font=ImageFont.truetype('DejaVuSans-Bold.ttf',size)
 d.text((x,y),s,fill=color,font=font,anchor='mm')
def wrap(n,x,y,z,radius,h,im,angle=0,arc=3.08):
 im.save(dpath/(n+'.png'))
 E.SubElement(a,'texture',name=n,type='2d',file='assets/details/'+n+'.png')
 E.SubElement(a,'material',name=n,texture=n,specular='.1',shininess='.3')
 verts=[];uv=[];faces=[]
 for i in range(65):
  t=i/64;theta=(t-.5)*2*arc+angle
  for j in range(2):
   verts.append([radius*np.sin(theta),-radius*np.cos(theta),j*h])
   uv.append([t,1-j])
  if i:
   k=2*i;faces.extend([[k-2,k,k+1],[k-2,k+1,k-1]])
 E.SubElement(a,'mesh',name=n,vertex=v(np.ravel(verts)),texcoord=v(np.ravel(uv)),face=' '.join(map(str,np.ravel(faces))),inertia='shell')
 E.SubElement(w,'geom',type='mesh',name=n,mesh=n,material=n,pos=v((x,y,z)),contype='0',conaffinity='0',mass='0')
ink='#182636';cream='#f7ebca'
for i,(product,shade,color) in enumerate([('WOOD OIL','NATURAL','#a64623'),('HARD WAX','SATIN','#254c52'),('WOOD STAIN','DARK OAK','#753b27'),('WOOD STAIN','HONEY','#bf6622'),('VARNISH','CLEAR MATT','#1e5367'),('PRIMER','WHITE','#40596e'),('ENAMEL','OXIDE RED','#932d24'),('ENAMEL','FOREST','#195140')]):
 n='finish'+str(i);x=-1.92+i*.116;y=1.535+[0,.012,-.014][i%3];z=2.176;h=[.131,.102,.146,.146,.17,.173,.124,.124][i];R=.050
 im=Image.new('RGB',(1536,640),cream);d=ImageDraw.Draw(im)
 d.rectangle((0,0,1535,167),fill=color);d.rectangle((0,468,1535,640),fill=color)
 for j in [18,146,485,624]:d.line((0,j,1535,j),fill=cream,width=4)
 txt(d,768,84,'RIDGE  /  MILL',54,cream);txt(d,768,214,'PROFESSIONAL   •   SERIES  0'+str(i+1),22,ink)
 txt(d,768,305,product,64,ink);txt(d,768,414,shade,44,color)
 txt(d,768,548,['750 ml','500 ml','1 L'][i%3]+'   •   INTERIOR',28,cream)
 for off in [100,1090]:
  txt(d,off+150,219,'SURFACE PREPARATION',20,ink)
  for j in range(10):d.line((off,253+j*17,off+310-j%3*25,253+j*17),fill=ink,width=5)
 for j in range(64):
  if (j*17)%7<4:d.rectangle((1020+j*4,515,1022+j*4,595),fill=cream)
 C(n,x,y,z,x,y,z+h,.097,'alloy')
 for j,(dz,dia,ht,m) in enumerate([(0,.105,.005,'alloy'),(.005,.102,.002,'iron'),(h-.009,.102,.004,'iron'),(h-.005,.106,.006,'alloy'),(h+.001,.094,.002,'iron'),(h+.003,.087,.002,'alloy')]):C(n+'rim'+str(j),x,y,z+dz,x,y,z+dz+ht,dia,m)
 wrap(n+'print',x,y,z+.007,R+.0005,h-.016,im,[.12,-.1,.24,.04][i%4])
 for j in [-1,1]:C(n+'lug'+str(j),x+j*.048,y,z+h*.72,x+j*.054,y,z+h*.72,.013,'iron')
 if i in [2,4,5]:
  for j in range(16):
   def bail(t):return (x+.053*np.cos(t),y-.056*np.sin(t),z+h*.72-.078*np.sin(t))
   C(n+'wire'+str(j),*bail(j*np.pi/16),*bail((j+1)*np.pi/16),.0023,'iron')
E.SubElement(a,'material',name='wc_enamel',rgba='.047 .19 .61 1',specular='.38',shininess='.43')
B('rack',1.33,1.72,2.34,1.42,.07,.105,'pine',True)
for i in range(6):
 x=.75+i*.222;y=1.545;k='clamp'+str(i);top=2.37;low=top-[.32,.415,.265,.39,.344,.45][i];bottom=top-[.81,.94,.75,1.14,1.01,1.25][i]
 B(k+'steel',x,y,(top+bottom)/2,.026,.014,top-bottom,'iron' if i>=4 else 'coal',True)
 B(k+'ridge',x,y-.007,(top+bottom)/2,.009,.002,top-bottom,'iron')
 for side in [-1,1]:
  C(k+'peg'+str(side),x+side*.026,1.7,2.332,x+side*.026,1.495,2.332,.017,'alloy')
 def profile(name,points,Z,mat='enamel',depth=.034,Y=y):
  pts=[[u/1000,j*depth/2,t/1000] for j in (-1,1) for u,t in points]
  E.SubElement(a,'mesh',name=k+name,vertex=v(np.ravel(pts)))
  E.SubElement(w,'geom',type='mesh',name=k+name,mesh=k+name,material='wc_'+mat,pos=v([x,Y,Z]),contype='0',conaffinity='0')
 def bolt(name,u,Z):
  C(k+name,x+u,y-.021,Z,x+u,y-.026,Z,.012,'alloy')
  C(k+name+'slot',x+u,y-.026,Z,x+u,y-.027,Z,.006,'coal')
 if i<4:
  profile('upper',[(-26,-30),(-27,21),(-16,34),(23,33),(109,-13),(108,-35),(68,-36),(18,-27)],top)
  profile('slider',[(-38,-45),(-39,31),(-28,46),(32,46),(49,28),(43,-42),(26,-56)],low)
  profile('lower',[(18,-47),(50,-38),(108,37),(108,64),(73,64),(24,29)],low)
  profile('grip',[(-33,-36),(-12,-39),(-4,-132),(-11,-161),(-42,-160),(-37,-119)],low)
  profile('rubber',[(-29,-58),(-15,-60),(-12,-126),(-19,-149),(-34,-149)],low,'coal',.036)
  profile('trigger',[(12,-46),(30,-42),(61,-126),(58,-147),(37,-151),(21,-106)],low,'coal',.021)
  profile('lever',[(41,-18),(65,-42),(77,-80),(63,-64)],low,'gold',.019)
  im=Image.new('RGB',(512,132),'#ffbf25');d=ImageDraw.Draw(im)
  txt(d,256,65,'RAPID  •  '+str([600,750,500,900][i]),61,ink)
  wrap(k+'badge',x,y+.175,low-.025,.2,.018,im,arc=.165)
  for j in range(3):
   C(k+'web'+str(j),x+.049+j*.012,y-.018,low+.003+j*.015,x+.067+j*.012,y-.018,low+.025+j*.015,.004,'enamel')
  for j in range(5):B(k+'rib'+str(j),x+.032+j*.004,y-.011,low-.078-j*.013,.019,.003,.003,'iron',euler='0 .32 0')
  for j,(u,Z) in enumerate([(-.012,top),(.081,top-.018),(-.021,low+.024),(.028,low+.022)]):bolt('stud'+str(j),u,Z)
  for j,Z in enumerate([top-.043,low+.072]):
   B(k+'pad'+str(j),x+.091,y,Z,.058,.047,.021,'coal')
   B(k+'padedge'+str(j),x+.091,y,Z+(-1 if j==0 else 1)*.011,.054,.045,.004,'gold')
  B(k+'stop',x,y,bottom+.006,.03,.019,.012,'coal')
 else:
  for j,Z in enumerate([top,low]):
   profile('cast'+str(j),[(-21,-26),(-21,24),(25,24),(130,12),(130,-10),(17,-25)],Z,'iron')
   bolt('rivet'+str(j),0,Z)
  X=x+.109
  C(k+'shaft',X,y,low-.097,X,y,low+.095,.017,'alloy')
  for j in range(30):C(k+'thread'+str(j),X,y,low+.016+j*.0025,X,y,low+.017+j*.0025,.019,'iron')
  for j,Z in enumerate([top-.018,low+.096]):C(k+'shoe'+str(j),X,y,Z-.008,X,y,Z+.008,.049,'scarlet')
  C(k+'wood',X,y,low-.217,X,y,low-.096,.041,'scarlet')
  for j in range(3):C(k+'ring'+str(j),X,y,low-.119-.039*j,X,y,low-.114-.039*j,.043,'coal')
  C(k+'cap',X,y,low-.098,X,y,low-.081,.029,'alloy')
cam('finishes',(-1.435,.63,2.38),(-1.514,1.535,2.246),37)
cam('tools',(1.21,.05,1.975),(1.35,1.545,1.785),49)
