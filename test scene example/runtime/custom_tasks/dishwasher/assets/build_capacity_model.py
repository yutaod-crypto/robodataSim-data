"""Capacity-constrained rack variant; preserves the original photo reconstruction."""
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
BAY_X = .125
BAY_Y = (-.100, .100)
BAY_HALF = .097
FLOOR_Z = .006
SHELF_Z = .194
RACK_TRAVEL = .43


def build():
    root = ET.parse(HERE / 'robosuite_dishwasher.xml').getroot()
    root.set('model', 'capacity_dishwasher')
    rack = root.find(".//body[@name='basket']")
    for geom in list(rack.findall('geom')):
        if geom.get('name', '').startswith(('plate_tine_', 'shelf_', 'cup_shelf_')):
            rack.remove(geom)
    rack.find("joint[@name='rack_slide']").set('range', f'0 {RACK_TRAVEL}')
    rack.find('inertial').set('mass', '2.6')
    rack.find('inertial').set('diaginertia', '.06 .07 .09')

    def box(name, pos, size, material='steel'):
        ET.SubElement(rack, 'geom', name=name, type='box',
                      pos=' '.join(map(str, pos)), size=' '.join(map(str, size)),
                      material=material, group='0', friction='.8 .005 .0001',
                      solref='.01 1', solimp='.95 .99 .001')

    # Solid support removes holes under small objects. The raised left compartment
    # reserves the otherwise-unused lower volume, so it cannot bypass capacity.
    box('capacity_floor', (0, 0, .003), (.235, .200, .003))
    box('raised_small_compartment', (-.1035, 0, .100), (.1315, .200, .094))
    # Two 194 x 194 mm lower bays: either large item fits either bay.
    box('bay_outer_wall', (.225, 0, .059), (.003, .200, .053), 'wire')
    for name, y, half in [('front', -.200, .003), ('divider', 0, .003), ('back', .200, .003)]:
        box('bay_' + name, (.125, y, .059), (.097, half, .053), 'wire')
    # Low lip retains the upper item during smooth retraction without covering it.
    for y in [-.200, .200]:
        box(f'shelf_lip_{y}', (-.1035, y, .203), (.1315, .003, .009), 'wire')
    box('shelf_outer_lip', (-.235, 0, .203), (.003, .200, .009), 'wire')
    box('shelf_inner_lip', (.025, 0, .203), (.003, .200, .009), 'wire')
    ET.indent(root, space='  ')
    path = HERE / 'robosuite_dishwasher_capacity.xml'
    ET.ElementTree(root).write(path, encoding='unicode', xml_declaration=True)
    print(path)


if __name__ == '__main__':
    build()
