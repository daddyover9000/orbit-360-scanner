"""Estimate a circular free-space envelope, only after coded paper correspondence."""
import numpy as np,cv2 as cv
from scipy import ndimage as nd
from skimage.measure import find_contours
def refine(phi,views,info,rgb,free):
    status=info['internal_geometry']={'certified':False,'state':'No corroborated path. Blind pockets, paint and hidden surfaces unresolved.'}
    s=info.get('support')
    if not s or not s['consistent'] or 'V0' not in free or len(free)<3:return
    status['state']='Observed rays only. Profile ambiguous.'
    K,D=map(np.array,[info['K'],info['distortion']])
    rays={}
    for n,P,m,*_ in views:
        if n not in free:continue
        mask=free[n]
        labels,num=nd.label(mask)
        sizes=np.bincount(labels.ravel())[1:]
        if not len(sizes) or sizes.sum()-sizes.max()>max(10,sizes.max()*.02):return
        mask=labels==(sizes.argmax()+1)
        y,x=np.where(mask)
        l,t=int(min(x)-10),int(min(y)-10)
        sl=np.s_[t:max(y)+11,l:max(x)+11]
        gray=cv.cvtColor(cv.undistort(rgb(n),K,D)[sl],cv.COLOR_RGB2GRAY)
        core=mask[sl]
        # Locate transition into white paper. Keep black dots inside a closed contour.
        field=gray.astype(float)
        field[~nd.binary_dilation(core,iterations=5)]=0
        field[nd.binary_erosion(core,iterations=2)]=245
        contours=find_contours(field,128)
        if not contours:return
        uv=max(contours,key=len)[:,::-1]+[l,t]
        if len(uv)<40:return
        H=np.linalg.inv(P[:,[0,1,3]])
        xy=cv.perspectiveTransform(uv[None],H)[0]
        C=-np.linalg.solve(P[:,:3],P[:,3])
        rays[n]=(xy,(C[:2]-xy)/C[2])
    # Fit the limiting interval of an approximately round aperture.
    # A boundary ray must graze either the board end or the limiting upper section.
    from scipy.optimize import least_squares
    base=rays['V0'][0]
    a=np.linalg.lstsq(np.c_[2*base,np.ones(len(base))],(base**2).sum(1),rcond=None)[0]
    height=s['height']
    v=np.vstack([r[1] for r in rays.values()])
    x=np.vstack([r[0] for r in rays.values()])
    def residual(q):
        c=q[:2];r,h=q[2:]
        return np.maximum(np.linalg.norm(x-c,axis=1),np.linalg.norm(x+h*v-c,axis=1))-r
    rad=np.median(np.linalg.norm(base-a[:2],axis=1))
    result=least_squares(residual,[*a[:2],rad,height*.8],bounds=([-40,-40,.3,.01],[40,40,40,height]),loss='cauchy',f_scale=.09)
    center=result.x[:2];size,limit=result.x[2:]
    errors=abs(residual(result.x))
    frac=float(np.mean(errors<.17))
    status.update(inliers=frac,limiting_height_mm=float(limit),candidate_mm=2*size)
    if frac<.69 or size<1.8 or limit<.15*height:return
    z=np.linspace(0,height,33)
    radius=np.full_like(z,size)
    # Extend only to the support given by observed rays above the constraint.
    for i,h in enumerate(z):
        if h>limit:
            radius[i]=max(size,np.percentile(np.linalg.norm(x+h*v-center,axis=1),95))
    # Envelope is a minimum radial explanation, not a measurement of unseen steps.
    status.update(center=center.tolist(),z_mm=z.tolist(),ray_diameter_mm=(2*radius).tolist(),state='Circular ray envelope only. Entrance flare, hidden steps and fit unverified.')
    from rimprobe import reliable_step
    stepfit=reliable_step(info,rgb)
    if stepfit:status['provisional_upper_rim']=stepfit
    x,y=np.mgrid[:phi.shape[0],:phi.shape[1]]*.5-37.75
    rho=np.hypot(x-center[0],y-center[1])
    for k in range(min(len(phi[0,0]),int(height*2)+2)):
        hh=k*.5+.25
        rad=np.interp(hh,z,radius)
        if stepfit and hh>limit:
            rad=max(rad,stepfit['radius_mm'])
        np.minimum(phi[:,:,k],rho-rad,out=phi[:,:,k])
