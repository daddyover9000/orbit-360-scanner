import hashlib
from engine import *
from functools import lru_cache
seen={}
@lru_cache(maxsize=12)
def saved(path,stamp):
    return inspect(decode(path.read_bytes()))
def evaluate(im,slot,files,scale,d,stamp):
    xyz,p,mask,_,_=inspect(im)
    sharp=cv.Laplacian(cv.cvtColor(im,cv.COLOR_RGB2GRAY),cv.CV_32F).var()
    require(sharp>55,'Hold still and refocus')
    h,w=im.shape[:2]
    obs=[(xyz,p)]
    for n in ['D1','B1','B7','D4']:
        if n in files:
            path=files[n];x,u,m,*_=saved(path,path.stat().st_mtime_ns)
            require(m.shape==mask.shape,'Restore the original landscape resolution')
            obs.append((x,u))
    flags=cv.CALIB_FIX_PRINCIPAL_POINT|cv.CALIB_FIX_ASPECT_RATIO|cv.CALIB_ZERO_TANGENT_DIST|cv.CALIB_FIX_K3|cv.CALIB_FIX_K2
    if len(obs)==1:flags|=cv.CALIB_FIX_K1
    rms,K,D,R,T=cv.calibrateCamera([a*scale for a,b in obs],[b for a,b in obs],(w,h),None,None,flags=flags)
    require(.38*w<K[0,0]<2*w and rms<1.6,'Flatten board and show sharp markers')
    pos=(-cv.Rodrigues(R[0])[0].T@T[0]).ravel()
    x,y,z=pos;rad=np.hypot(x,y);az=np.degrees(np.arctan2(x,y))%360
    target=30*(int(slot[1:])-1);off=(az-target+180)%360-180
    desired={'D':51,'A':134,'B':277,'C':545,'V':230}[slot[0]]
    distance=(0 if slot=='V0' else 56) if slot.startswith('V') else 300
    delta=abs(rad-distance)
    if slot!='V0':require(abs(off)<10,f'Move {abs(off):.0f}° '+('counterclockwise' if off>0 else 'clockwise')+' around the board')
    require(delta<(10 if distance<100 else 42),f'Radius {rad:.0f} → {distance} mm')
    require(abs(z-desired)<max(20,desired*.13),f'Lens height {z:.0f} → {desired} mm')
    signature=hashlib.sha256(im).digest()
    prev=seen.get(d)
    require(not prev or stamp>prev[0],'Stale frame')
    require(not prev or signature!=prev[2],'Duplicate frame. Wait for a new frame')
    seen[d]=(stamp,slot,signature,pos)
    if len(seen)>32:seen.pop(next(iter(seen)))
    stable=bool(prev and prev[1]==slot and 180<=stamp-prev[0]<4500 and np.linalg.norm(pos-prev[3])<7)
    return dict(accepted=stable,slot=slot,position=pos.round(1).tolist(),rms=round(rms,3),corners=len(p),sharpness=round(float(sharp)),message='Saved' if stable else 'Steady for one more frame')
