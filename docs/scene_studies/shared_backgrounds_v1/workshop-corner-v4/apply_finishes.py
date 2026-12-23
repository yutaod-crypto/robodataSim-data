"""Apply the visual layer while keeping the original workshop collision proxies."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

def apply(tree):
    layer = ET.parse(Path(__file__).with_name('finishes.xml'))
    assets, world = tree.find('asset'), tree.find('worldbody')
    assets.extend(layer.find('asset'))
    for key, spec, gloss in [('iron', .32, .46), ('alloy', .48, .55),
                             ('green', .27, .39), ('gold', .38, .44)]:
        assets.find(f"material[@name='wc_{key}']").attrib.update(
            specular=str(spec), shininess=str(gloss))
    new = layer.find('worldbody')
    names = {g.get('name') for g in new if g.get('name')}
    for geom in list(world.findall('geom')):
        name = geom.get('name', '')
        if name in names or re.fullmatch(r'shop_(bed|stock|spindle|turn|foot|blank)\d*', name):
            if geom.get('contype') == geom.get('conaffinity') == '0':
                world.remove(geom)
            else:
                geom.attrib.pop('material', None)
                geom.set('rgba','0 0 0 0')
                if name in names:
                    geom.set('name',name+'_collision')
    world.extend(new)
