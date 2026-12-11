"""Procedural food surfaces. Visual meshes do not change mass or collision."""
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial import Delaunay
from .build import v


def mesh(asset,body,name,vertices,faces,color):
    E.SubElement(asset,'mesh',name=name,inertia='shell',vertex=v(np.asarray(vertices).ravel()),face=' '.join(map(str,np.asarray(faces,dtype=int).ravel())))
    E.SubElement(body,'geom',name=name,type='mesh',mesh=name,rgba=color,group='1',mass='0',contype='0',conaffinity='0')


def outline(hx,hy,n=72):
    t=np.arange(n)*2*np.pi/n
    return np.c_[hx*np.sign(np.cos(t))*abs(np.cos(t))**.42,hy*np.sign(np.sin(t))*abs(np.sin(t))**.42]


def shell(asset,body,name,hx,hy,bottom,top,color,rng,rough=.00025,cap=True):
    border=outline(hx,hy);vertices=[];faces=[];n=len(border)
    for scale,z in ((.93,bottom), (1.,bottom+.002),(1.,top-.002),(.94,top)):
        vertices.extend([[x*scale,y*scale,z+rng.uniform(-rough,rough)] for x,y in border])
    for layer in range(3):
        for j in range(n):
            a=layer*n+j;b=layer*n+(j+1)%n;c=b+n;d=a+n;faces.extend([[a,b,c],[a,c,d]])
    vertices.extend([[0,0,bottom],[0,0,top]])
    for j in range(n):
        faces.append([4*n,(j+1)%n,j])
        if cap:faces.append([4*n+1,3*n+j,3*n+(j+1)%n])
    mesh(asset,body,name,vertices,faces,color)


def tube(asset,body,name,points,radius,color,sides=5):
    points=np.asarray(points);verts=[];faces=[]
    for p in points:
        verts.extend([p+[0,np.cos(t)*radius,np.sin(t)*radius] for t in np.linspace(0,2*np.pi,sides,endpoint=False)])
    for i in range(len(points)-1):
        for j in range(sides):
            a=i*sides+j;b=i*sides+(j+1)%sides;faces.extend([[a,b,b+sides],[a,b+sides,a+sides]])
    mesh(asset,body,name,verts,faces,color)


def add_food(asset,body,name,kind,length,width,height,seed=0):
    rng=np.random.default_rng(seed)
    if kind=='meat':
        shell(asset,body,name+'_skin',length/2,width/2,0,height,'.37 .135 .068 1',rng,rough=.00055)
        # Continuous top, gently domed, with irregular browned patches.
        for j in range(45):
            x=rng.uniform(-length*.44,length*.44);y=rng.uniform(-width*.40,width*.40)
            r=rng.uniform(.0008,.0024);t=np.arange(7)*2*np.pi/7
            pts=np.c_[x+np.cos(t)*r,y+np.sin(t)*r*.7,np.full(7,height+.0006)]
            mesh(asset,body,name+f'_mottle{j}',np.vstack(([x,y,height+.00065],pts)),[[0,k+1,(k+1)%7+1] for k in range(7)],'.48 .22 .11 1' if j%3 else '.25 .085 .033 1')
        for j,x in enumerate(np.linspace(-length*.40,length*.40,8)):
            yy=np.linspace(-width*.37,width*.37,8);xx=x+yy*.2
            tube(asset,body,name+f'_sear{j}',np.c_[xx,yy,np.full(8,height+.00035)],.00065,'.20 .075 .035 1')
    else:
        # Three folded ruffled sheets. Primitive contact proxy remains planar.
        for layer in range(3):
            verts=[];faces=[];nx,ny=30,12
            for i,x in enumerate(np.linspace(-length/2,length/2,nx)):
                for j,t in enumerate(np.linspace(-1,1,ny)):
                    y=t*width/2*(.9+.06*np.sin(i*1.7+layer))
                    z=.002+layer*.0035+.0013*np.sin(x*155+layer)+.0016*(abs(t)**3)*(1+np.sin(i*2.4+layer))
                    verts.append([x,y,z])
            for i in range(nx-1):
                for j in range(ny-1):
                    a=i*ny+j;faces.extend([[a,a+ny,a+1],[a+1,a+ny,a+ny+1]])
            mesh(asset,body,name+f'_leaf{layer}',verts,faces,['.16 .36 .025 1','.27 .49 .045 1','.39 .62 .085 1'][layer])
        xx=np.linspace(-length*.48,length*.48,32)
        top=lambda x:.009+.0013*np.sin(x*155+2)+.0007
        tube(asset,body,name+'_midrib',np.c_[xx,xx*0,top(xx)],.00055,'.65 .77 .24 1')
        for j,x in enumerate(np.linspace(-length*.40,length*.40,10)):
            for sign in (-1,1):
                t=np.linspace(0,1,7);xs=x+t*.008
                tube(asset,body,name+f'_vein{j}_{sign}',np.c_[xs,sign*t*width*.43,top(xs)+.0001],.00022,'.55 .71 .18 1')


def add_bread(asset,body,name,hx,hy,seed=0):
    rng=np.random.default_rng(seed)
    shell(asset,body,name+'_loaf_crust',hx,hy,0,.0148,'.57 .30 .105 1',rng,rough=.0002,cap=False)
    # Crumb is a continuous soft-looking top with irregular shallow holes.
    border=outline(hx-.0024,hy-.0024,84)
    xs=np.linspace(-hx+.003,hx-.003,max(15,round(hx/.0015)))
    ys=np.linspace(-hy+.003,hy-.003,29)
    points=np.array([[x,y] for x in xs for y in ys])
    points+=rng.uniform(-.00035,.00035,points.shape)
    inside=(abs(points[:,0])/(hx-.0024))**(2/.42)+(abs(points[:,1])/(hy-.0024))**(2/.42)<1
    points=points[inside]
    points=np.vstack([points,border]);tri=Delaunay(points)
    holes=np.c_[rng.uniform(-hx+.006,hx-.006,80),rng.uniform(-hy+.005,hy-.005,80)]
    radii=rng.uniform(.0006,.00145,len(holes))
    delta=points[:,None,:]-holes[None,:,:]
    depress=np.max(.0018*np.exp(-np.sum(delta**2,axis=2)/(2*radii[None,:]**2)),axis=1)
    z=.0145-depress+rng.uniform(-.00012,.00012,len(points))
    mesh(asset,body,name+'_soft_crumb',np.c_[points,z],tri.simplices,'.94 .81 .57 1')
    for j,(x,y) in enumerate(holes):
        # Subtle shaded inner pores rather than a visible honeycomb lattice.
        t=np.arange(8)*2*np.pi/8;r=radii[j]*.48
        verts=np.c_[x+np.cos(t)*r,y+np.sin(t)*r*.75,np.full(8,.01285)]
        mesh(asset,body,name+f'_bread_pore{j}',verts,[[0,k,k+1] for k in range(1,7)],'.72 .54 .30 1')
