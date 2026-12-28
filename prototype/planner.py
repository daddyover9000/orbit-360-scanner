from functools import lru_cache
from engine import *
from guide import order
def plan(files,scale):
    names=[n for n in files if n in order]
    if len(names)!=len(files):return dict(note='Custom setup. Use manual stations and Build. No automatic guidance.')
    for s in ('B1' if 'B1' in names and 'D1' not in names else 'D1','B7'):
        if s not in names:return dict(station=s,note='Front at low tilt, then back at 40°. Keep the object still. Measure both guide edges before the second shot.')
    items={};detail=texture=0.
    for n in names:
        f=files[n]
        items[n],t,z=analyze(f,f.stat().st_mtime_ns)
        texture+=t
        detail=max(detail,z)
    texture/=len(names)
    views,info=solve(items,scale,planning=True)
    p=np.mgrid[-37:38:2,-37:38:2,1:80:2].reshape(3,-1).T.astype('f')
    def coords(p,P):
        q=p@P[:,:3].T+P[:,3]
        return np.rint(q[:,:2]/q[:,2:]).astype(int).T
    for _,P,m,*_ in views:
        x,y=coords(p,P)
        p=p[(x>=0)&(x<m.shape[1])&(y>=0)&(y<m.shape[0])]
        x,y=coords(p,P);p=p[m[y,x]]
    require(len(p)>12,'Too little overlap. Check stations and masks.')
    # Sparse alternate volume retains a witness for every occupied projection bin.
    keep=np.zeros(len(p),bool)
    for _,P,m,*_ in views:
        x,y=coords(p,P)
        keep[np.unique((x//9)*10000+y//9,return_index=True)[1]]=True
    span=np.ptp(p,axis=0)+2
    def vector(n):
        a,e=np.radians([30*(int(n[1:])-1),dict(A=20,B=40,C=60,D=5)[n[0]]])
        return np.array([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e)])
    V=np.array([vector(n) for n in names])
    sides=[n for n in names if n in ['D4','D10']]
    risk=detail>.055
    high=any(n.startswith('C') for n in names)
    low=np.abs(V[V[:,2]<.2])
    support=np.sum(low<.2,axis=0)
    labels=['limited' if i<2 else 'paired' for i in support]
    if not sides:labels[1]='weak'
    def value(n):
        v=vector(n)
        h=np.cross(v,[0,0,1]);h/=np.linalg.norm(h)
        xy=np.floor(p@np.array([h,np.cross(h,v)]).T/3).astype(int)
        ids=xy[:,0]*100+xy[:,1]
        loss=1-len(np.unique(ids[keep]))/len(np.unique(ids))
        return loss*2+1-max(V@v)+(.38 if n[0]=='D' else 0)+(.4 if texture>.04 and n.startswith("B") else 0)+(.65 if risk and n[0]=='C' and not high else 0)
    pool=[n for n in order if n not in names]
    if not sides:pool=['D4','D10']
    elif len(names)==3:pool=['C2','C12'] if 'D4' not in sides else ['C10','C8']
    elif len(names)<6 and len(low)<4:pool=[n for n in pool if n.startswith('D')]
    elif not high:pool=[n for n in pool if n.startswith('C')]
    target=12 if risk else 8 if span.max()/span.min()>1.65 else 6
    nxt=max(pool,key=value) if pool else None
    stop=len(names)>=target and high and len(low)>=4 or not nxt
    note=f'Budget {target}–{min(28,target+4)} total, revised each shot. Rough envelope (2 mm grid, 76 mm means possible clipping) '+', '.join(f'{a} {int(d)} mm {l}' for a,d,l in zip('XYZ',span,labels))+'. Coverage only. '
    note+=('Possible opening, step or internal edge. ' if risk else 'No strong internal cue. ')+('Weak texture. ' if texture<.04 else 'Texture present, depth unverified. ')
    note+=('Pause for preview. Build and inspect. ' if stop else 'Continue for '+('elevated detail. ' if nxt.startswith('C') else 'side and outline coverage. '))
    note+='Hidden depth, holes and bottom unknown. Never fit-certified.'
    if stop and risk:note+=' Check directly. For textured cavities try manual T1–9.'
    return dict(station=None if stop else nxt,optional=nxt if stop else None,note=note,mm=span.tolist(),support=labels,risk=bool(risk),texture=texture,rms=info['rms_px'],budget=target)

@lru_cache(maxsize=28)
def analyze(file,stamp):
        im=decode(file.read_bytes())
        x,u,m,l,g=inspect(im)

        c=max(cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],key=cv.contourArea)
        inside=cv.erode(m,np.ones((9,9),np.uint8))>0
        grey=cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_RGB2GRAY),(5,5),1.2)
        texture=float(((abs(cv.Laplacian(grey,cv.CV_32F))>6)&inside).sum()/max(1,inside.sum()))
        detail=max(g*8,1-cv.contourArea(c)/max(1,cv.contourArea(cv.convexHull(c))),float(((cv.Canny(grey,26,70)>0)&inside).sum()/max(1,inside.sum()))*4)
        return (x,u,m,l,g),texture,detail
