from pathlib import Path
import json,sys,shutil,xml.etree.ElementTree as E
import numpy as np
from PIL import Image,ImageEnhance
p=Path(sys.argv[1]).resolve();src=p/'assets/real-surfaces';out=p/'assets/derived';out.mkdir(exist_ok=True)
def adjusted(name,dst,contrast=1,brightness=1,crop=None):
 im=Image.open(src/name).convert('RGB')
 if crop:im=im.crop(crop)
 im=ImageEnhance.Contrast(im).enhance(contrast);im=ImageEnhance.Brightness(im).enhance(brightness);im.resize((2048,2048),Image.Resampling.LANCZOS).save(out/dst)
adjusted('wood_table_001_color.png','wood.png',.9,1.35)
adjusted('white_plaster_02_color.png','plaster.png',.28,1.25)
adjusted('concrete_floor_02_color.png','floor.png',.18,1.10)
adjusted('blue_metal_plate_color.png','blue.png',.8,1.2,crop=(300,300,1050,1250))
adjusted('metal_clean_color.png','steel.png',.8,1.0)
adjusted('cardboard_color.png','cardboard.png',.8,.95)
xml=p/'packing_station.xml';r=E.parse(xml);root=r.getroot();shutil.copy2(xml,p/'packing_station_flat.xml')
a=root.find('asset')
E.SubElement(root,'statistic',{'center':'0 .5 1','extent':'5'})
root.find('visual/map').set('shadowclip','.8')
root.find('visual/map').set('zfar','10')
root.find('visual/quality').set('shadowsize','8192')
# Cubic mapping gives vertical panels surface detail instead of stretched top-face UVs.
for mat,file,spec,shin in [('wood','wood.png',.18,.20),('wall','plaster.png',.04,.03),('floor','floor.png',.08,.06),('blue','blue.png',.24,.25),('metal','steel.png',.48,.45),('kraft','cardboard.png',.04,.03)]:
 tex='real_'+mat;E.SubElement(a,'texture',{'name':tex,'type':'cube','file':'assets/derived/'+file,'colorspace':'sRGB'})
 m=a.find(f"material[@name='{mat}']");m.set('texture',tex);m.set('rgba','1 1 1 1');m.set('texuniform','false');m.set('specular',str(spec));m.set('shininess',str(shin))
# Same objects / collision model. Reduce the flat headlight fill so texture is readable.
head=root.find('visual/headlight');head.set('ambient','.22 .22 .22');head.set('diffuse','.16 .16 .16')
for l in root.findall('worldbody/light'):
 if l.get('name')=='warm_key':l.set('diffuse','.53 .51 .48');l.set('ambient','.20 .20 .20')
 if l.get('name')=='window_fill':l.set('diffuse','.34 .37 .41')
E.indent(root);r.write(xml,encoding='unicode')
print('Applied real surface maps to packing station; object inventory preserved')
