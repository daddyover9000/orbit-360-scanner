from engine import *
from scipy.optimize import least_squares
from skimage.measure import find_contours
def fit(images,kind,scale):
    require(kind in ('block','round'),'Select the known shape')
    require(1<=len(images)<=4,'Use a fresh project with 1 to 4 oblique photos including B3')
    require("B3" in images,"Use B3 first. A shallow view can hide an opening.")
    sets=[]
    for name,im in images.items():
        X,u,mask,L,gap=inspect(im)
        require(gap<.005,'Visible gap. Do not assume solid geometry')
        h,w=mask.shape
        flags=cv.CALIB_FIX_K1|cv.CALIB_FIX_K2|cv.CALIB_FIX_K3|cv.CALIB_FIX_PRINCIPAL_POINT|cv.CALIB_FIX_ASPECT_RATIO|cv.CALIB_ZERO_TANGENT_DIST
        rms,K,D,R,T=cv.calibrateCamera([X*scale],[u],(w,h),None,None,flags=flags)
        rot=cv.Rodrigues(R[0])[0]
        P=K@np.column_stack([rot,T[0]])
        x,y,z=(-rot.T@T[0]).ravel()
        elev=np.degrees(np.arctan2(z-25,np.hypot(x,y)))
        az=np.degrees(np.arctan2(x,y))%90
        if name=="B3":require(31<elev<49 and abs((np.degrees(np.arctan2(x,y))-60+180)%360-180)<13,"Return to B3 at 40 degrees.")
        require(rms<1 and .5*w<K[0,0]<1.6*w and 13<elev<49 and (kind=='round' or 16<az<74),'Use an oblique A2 or B3 view. Keep the entire board in frame.')
        # Subpixel boundary at half the interior chroma contrast.
        c=np.ptp(im.astype('f'),axis=2)
        c[cv.dilate(mask,np.ones((11,11),np.uint8))==0]=0
        level=np.median(c[mask>0])/2
        edge=max(find_contours(c,level),key=len)[:,::-1]
        require(len(edge)>80,'Edge contrast insufficient')
        sets.append((P,edge,rms))
    if kind=='block':
        corners=np.array([[i,j,k] for i in [-.5,.5] for j in [-.5,.5] for k in [0,1]])
    else:
        t=np.arange(96)*np.pi/48
        corners=np.vstack([np.stack((.5*np.cos(t),.5*np.sin(t),np.full(96,z)),1) for z in (0,1)])
    def dims(a):return (a[2],a[3] if kind=='block' else a[2],a[-1])
    def contour(a,P):
        q=(corners*dims(a)+[a[0],a[1],0])@P[:,:3].T+P[:,3]
        return q[:,:2]/q[:,2:]
    t=np.arange(96)*np.pi/48
    dirs=np.stack([np.sin(t),np.cos(t)])
    def rough(a):return np.concatenate([(contour(a,P)@dirs).max(0)-(edge@dirs).max(0) for P,edge,_ in sets])
    def fine(a):
        res=[]
        for P,edge,_ in sets:
            v=contour(a,P)
            hull=v[cv.convexHull(v.astype('f'),returnPoints=False).ravel()]
            seg=np.roll(hull,-1,axis=0)-hull
            n=np.stack([seg[:,1],-seg[:,0]],1)/np.linalg.norm(seg,axis=1)[:,None]
            res.append((edge@n.T-(n*hull).sum(1)).max(1))
        return np.concatenate(res)
    ini=[0.,0.]+[30.]*(3 if kind=='block' else 2)
    bounds=([-24,-24]+[6]*(len(ini)-2),[24,24]+[74]*(len(ini)-2))
    a=least_squares(rough,ini,bounds=bounds).x
    fit=least_squares(fine,a,loss='soft_l1',bounds=bounds)
    a=fit.x
    residual=float(np.sqrt((fit.fun**2).mean()))
    require(residual<1.15 and np.percentile(abs(fit.fun),98)<2.7 and np.linalg.cond(fit.jac)<35,'Outline does not support this shape. Use general capture.')
    x,y,z=dims(a)
    model=trimesh.creation.box([x,y,z]) if kind=='block' else trimesh.creation.cylinder(x/2,z,sections=128)
    model.apply_translation([a[0],a[1],z/2])
    return model,dict(mm=list(dims(a)),assumption=kind,rms_px=float(max(i[2] for i in sets)),outline_rms_px=residual,stereo={'depth_mm':None},warnings=['Assumed solid geometry. Hidden features are untested. Verify all critical dimensions.'])
