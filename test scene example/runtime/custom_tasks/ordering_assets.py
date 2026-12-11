"""Small MJCF construction helpers for the category-five design prototypes."""
from pathlib import Path
import xml.etree.ElementTree as E


def vec(values):
    return ' '.join(str(float(v)) for v in values)


def box(body, name, pos, size, color=None, material=None, mass=.03, **extra):
    attrs = dict(name=name, type='box', pos=vec(pos), size=vec(size),
                 group='0', friction='1 .005 .0001', mass=str(mass))
    if color is not None:
        attrs['rgba'] = vec(color)
    if material:
        attrs['material'] = material
    attrs.update({k: str(v) for k, v in extra.items()})
    if attrs.get('contype') == '0' and attrs.get('conaffinity') == '0':
        attrs.update(group='1', mass='0')
        return E.SubElement(body, 'geom', attrs)
    geom = E.SubElement(body, 'geom', attrs)
    visual = dict(attrs, name=name+'_visual', group='1', contype='0', conaffinity='0', mass='0')
    E.SubElement(body, 'geom', visual)
    return geom


def document(name, asset_dir):
    root = E.Element('mujoco', model=name)
    E.SubElement(root, 'compiler', angle='radian')
    asset = E.SubElement(root, 'asset')
    for key, file in [('oak', 'oak.png'), ('picture', 'picture.png')]:
        E.SubElement(asset, 'texture', name=key, type='2d', file=str(Path(asset_dir)/file))
        E.SubElement(asset, 'material', name=key, texture=key, texrepeat='1 1',
                     specular='.12', shininess='.15')
    wb = E.SubElement(root, 'worldbody')
    outer = E.SubElement(wb, 'body')
    inner = E.SubElement(outer, 'body', name='object')
    for site, pos in [('bottom_site', (0, 0, -.01)), ('top_site', (0, 0, .2)),
                      ('horizontal_radius_site', (.2, 0, 0))]:
        E.SubElement(outer, 'site', name=site, pos=vec(pos), size='.001', rgba='0 0 0 0')
    return root, inner


def save(root, path):
    E.indent(root)
    E.ElementTree(root).write(path, encoding='unicode')


def textures(folder):
    """Original procedural wood grain and simple landscape artwork, no external assets."""
    import numpy as np
    from PIL import Image, ImageDraw
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(32)
    y, x = np.mgrid[:512, :512]
    grain = 7*np.sin(x*.16+2*np.sin(y*.012))+3*np.sin(x*.71+y*.018)+rng.normal(0, 1, x.shape)
    rgb = np.clip(np.array([181, 139, 88])[None, None, :]+grain[..., None], 0, 255).astype('uint8')
    Image.fromarray(rgb).save(folder/'oak.png')
    image = Image.new('RGB', (512, 512), '#d9e9e5')
    d = ImageDraw.Draw(image)
    d.ellipse((345, 55, 430, 140), fill='#e5b864')
    d.polygon([(0, 290), (120, 110), (310, 360), (425, 185), (512, 280), (512, 512), (0, 512)], fill='#638d95')
    d.polygon([(0, 350), (195, 230), (350, 390), (512, 300), (512, 512), (0, 512)], fill='#315f67')
    d.polygon([(0, 430), (160, 390), (330, 425), (512, 390), (512, 512), (0, 512)], fill='#d5ba8a')
    # The displayed frame's vertical axis is local -X; rotate the print so the
    # landscape is upright after the intended Y-axis turnover.
    image.transpose(Image.Transpose.ROTATE_90).save(folder/'picture.png')
