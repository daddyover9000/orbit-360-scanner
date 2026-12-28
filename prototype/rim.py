"""Measure visible entrance rim in its estimated top plane, not bright rear opening.
This is a separate experimental observation; must never certify hidden throat or fit.
"""
import cv2 as cv,numpy as np
from scipy import ndimage as nd
from skimage.measure import find_contours

def measure(views,info,rgb,free):
    s=info.get('support')
    if not s or not s.get('consistent') or not free or 'V0' not in free:return []
    # Global support-plane fit is a hypothesis. A stepped/occluded rim may lie on a different plane.
    if np.ptp(list(s['heights'].values()))>.65:return []
    n,P,m,*_=next(v for v in views if v[0]=='V0')
    im=cv.undistort(rgb(n),np.array(info['K']),np.array(info['distortion']))
    grey=cv.cvtColor(im,cv.COLOR_RGB2GRAY).astype('float32')
    env=nd.binary_fill_holes(m|free[n]); labels,k=nd.label(free[n]);out=[]
    plane=P[:,[0,1,3]].copy();plane[:,2]+=P[:,2]*s['height']; inv=np.linalg.inv(plane)
    for i in range(1,k+1):
        core=labels==i; area=int(core.sum())
        if area<35:continue
        radius=np.sqrt(area/np.pi); dist=nd.distance_transform_edt(~core)
        # Estimate unaffected nearby body luminance, rejecting holes next to the outer silhouette.
        ann=(dist>=max(4,.2*radius))&(dist<=max(8,.5*radius))&env&m
        if ann.sum()<60:continue
        body=float(np.median(grey[ann]));
        if body<35:continue
        # Darker sidewall and bright board need to be distinguished; only grow connected region.
        allowable=env&(dist<=max(5,.4*radius))&((grey<body*.72)|core)
        region=nd.binary_propagation(core,mask=allowable)
        if np.any(region & ~nd.binary_erosion(env,iterations=2)):continue
        region=nd.binary_fill_holes(region)
        contours=find_contours(region.astype(float),.5)
        if not contours:continue
        uv=max(contours,key=len)[:,::-1].astype('float32')
        if len(uv)<20:continue
        world=cv.perspectiveTransform(uv[None],inv)[0]
        corecont=max(find_contours(core.astype(float),.5),key=len)[:,::-1].astype('float32')
        coreworld=cv.perspectiveTransform(corecont[None],inv)[0]
        # Use measured boundary contour spans; a circle is only an optional observed fit.
        xy=np.ptp(world,axis=0);rear=np.ptp(coreworld,axis=0)
        center=np.median(world,axis=0)
        rad=np.linalg.norm(world-center,axis=1); diam=float(2*np.median(rad))
        circularity=float(np.std(rad)/max(np.mean(rad),1e-6))
        out.append(dict(center_xy=center.tolist(),rim_spans_mm=xy.tolist(),bright_opening_spans_mm=rear.tolist(),candidate_circle_mm=diam if circularity<.09 else None,plane_z_mm=s['height'],circularity=circularity,certified=False,warning='Visible entrance estimate on assumed support plane; actual bore throat unknown.'))
    return out
