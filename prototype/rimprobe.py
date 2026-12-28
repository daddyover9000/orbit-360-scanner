import numpy as np, cv2 as cv,json
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

def estimate(info,rgb):
    p=info.get('internal_geometry',{})
    if 'center' not in p or len(info.get('aperture_views',{}))<3:return {}
    center=np.array(p['center']);r0=p['candidate_mm']/2
    h=info['support']['height']; K=np.asarray(info['K']); D=np.asarray(info['distortion'])
    angles=np.linspace(0,2*np.pi,128,endpoint=False); rad=np.arange(max(.5,r0-.65),r0+4.8,.04)
    xy=center+rad[None,:,None]*np.stack([np.cos(angles),np.sin(angles)],axis=-1)[:,None,:]
    xyz=np.concatenate((xy,np.full(xy.shape[:-1]+(1,),h)),axis=-1)
    observations=[]
    for n in ['V0','V1','V7']:
        if n not in info['views']:continue
        P=np.asarray(info['views'][n]['projection'])
        q=xyz@P[:,:3].T+P[:,3]
        uv=(q[:,:,:2]/q[:,:,2:]).astype('f')
        im=cv.undistort(rgb(n),K,D)
        color=cv.remap(im,uv[:,:,0],uv[:,:,1],cv.INTER_LINEAR)
        outer=np.median(color[:,-15:].reshape(-1,3),axis=0)
        # Distinct saturated matte surface, compare with its local RGB (normalization) and luminance.
        dist=np.linalg.norm(color.astype(float)-outer,axis=-1)
        scores=gaussian_filter1d(np.median(dist,axis=0),2)
        # Largest transition toward well-supported full-intensity surface. A transition needs
        # a sustained surface-like band beyond it, and a distinct boundary inside.
        dg=-np.gradient(scores,rad)
        # candidate outer boundary beyond limiting bore
        ok=(rad>=r0-.15)&(rad<=r0+4.1)
        idx=np.where(ok)[0]
        peaks=idx[(dg[idx]>=np.roll(dg,1)[idx])&(dg[idx]>=np.roll(dg,-1)[idx])]
        valid=[]
        for i in peaks:
            if i<8 or i+10>=len(rad):continue
            before=np.median(scores[max(0,i-7):i-2]); after=np.median(scores[i+3:i+10])
            # Require surface color plateau, and significant contrast.
            if before-after>=6 and after<=18 and dg[i]>35:valid.append((float(rad[i]),float(dg[i]),float(before),float(after)))
        observations.append({'name':n,'outer':outer.tolist(),'peaks':valid})
    return {'throat':r0*2,'limiting':p['limiting_height_mm'],'height':h,'observations':observations}

def reliable_step(info,rgb):
    q=estimate(info,rgb)
    if len(q.get("observations",[])) != 3:return None
    r0=q["throat"]/2; h=q["height"]; z=q["limiting"]
    if z>=h-1.0:return None
    selected=[]
    for o in q["observations"]:
        candidates=[p for p in o["peaks"] if p[0]>r0+.60]
        if not candidates:return None
        selected.append(max(candidates,key=lambda m:m[1])[0])
    if np.ptp(selected)>.22:return None
    return dict(radius_mm=float(np.median(selected)), limiting_z_mm=float(z), views=[o["name"] for o in q["observations"]], spread_mm=float(np.ptp(selected)), hypothesis="Two-radius provisional profile; actual shoulder shape unverified; never certify.")
