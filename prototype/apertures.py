"""Conservative RGB free-space proposal from jointly observed overhead background.
Candidate holes are possible free sightlines only; results are preview, never fit certification.
"""
import cv2 as cv,numpy as np
from scipy.ndimage import binary_fill_holes
from pattern import dots

def pattern_score(h,im,P,scale):
    # Project the known dots on the actual calibration plane into the undistorted RGB image.
    # Match a dark center surrounded by the bright calibration paper; uniform paint cannot pass.
    d=dots();xy=d[:,:2]*scale;r=d[:,2]*scale
    angles=np.arange(8)*np.pi/4
    ring=xy[:,None,:]+(r+.38*scale)[:,None,None]*np.stack((np.cos(angles),np.sin(angles)),1)[None]
    center=xy[:,None,:]+np.stack((np.array([0.,1.,-1.,0.,0.]),np.array([0.,0.,0.,1.,-1.])),1)[None]*r[:,None,None]*.30
    def proj(q):
        v=q@P[:,:2].T+P[:,3];return np.int32(np.rint(v[...,:2]/v[...,2:]))
    cp,rp=proj(center),proj(ring)
    def valid(q):return (q[...,0]>=0)&(q[...,1]>=0)&(q[...,0]<h.shape[1])&(q[...,1]<h.shape[0])
    ids=np.where(valid(cp).all(1)&valid(rp).all(1))[0];count=match=0
    grey=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    for i in ids:
        cx,cy=cp[i].T;rx,ry=rp[i].T
        if not h[cy,cx].all() or not h[ry,rx].all():continue
        count+=1;dark=float(np.median(grey[cy,cx]));light=float(np.median(grey[ry,rx]));match+=int(dark<135 and light>175 and light-dark>65)
    return count,match

def proposals(views,info,rgb):
    K,D=np.array(info['K']),np.array(info['distortion']); results={}; diag={}
    for n,P,m,*_ in views:
        if not n.startswith('V'):continue
        im=cv.undistort(rgb(n),K,D)
        mx=(np.min(im,axis=2)>200)&(np.ptp(im,axis=2)<22)
        # Exclude boundary bleed; demand a surrounded interior background patch.
        interior=cv.erode(m.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
        raw=(mx&interior).astype('uint8')
        num,labels,stats,_=cv.connectedComponentsWithStats(raw)
        holes=[];H=np.linalg.inv(P[:,[0,1,3]]);diag[n]=[]
        for i in range(1,num):
            if stats[i,4]<35:continue
            h=binary_fill_holes(labels==i)&interior
            # A black calibration mark entirely surrounded by white belongs to the board, not the part.
            q=np.column_stack(np.where(h)[::-1]).astype('float32')
            floor=cv.perspectiveTransform(q[None],H)[0]
            # Represent evidence at half-mm resolution in actual calibrated board coordinates.
            cells=np.round(floor/.5).astype(int); footprint=set(map(tuple,cells.tolist()))
            if len(footprint)<5:continue
            count,match=pattern_score(h,im,P,float(info.get('board_factor',1)))
            diag[n].append(dict(candidate_pixels=int(h.sum()),expected_dots=count,matched_dots=match))
            required=3 if n=="V0" else 1
            if count<required or match<required or match/max(count,1)<.65:continue
            holes.append((h,footprint))
        results[n]=holes
    info['pattern_checks']=diag
    accepted={}
    if 'V0' not in results:return accepted
    # A second differently located camera must corroborate the same exposed board region.
    for h,f in results['V0']:
        corroborated=[]
        for n,candidates in results.items():
            if n=='V0':continue
            for h2,f2 in candidates:
                overlap=len(f&f2)/max(1,min(len(f),len(f2)))
                if overlap>=.45:corroborated.append((n,h2))
        if len({n for n,_ in corroborated})<2:continue
        accepted['V0']=accepted.get('V0',np.zeros_like(h))|h
        for n,h2 in corroborated:accepted[n]=accepted.get(n,np.zeros_like(h2))|h2
    return accepted
