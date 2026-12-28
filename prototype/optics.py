from engine import *
def mirror(data,scale):
    im=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
    require(im is not None and 2400<=im.shape[1]<=4400,'Mirror requires 2400–4400 px landscape')
    h,w=im.shape[:2]
    cx,cy=w//2,h//2
    r=int(.1765*w)
    rects=[(cx-r,cy-r,cx+r,cy+r),(cx-r,0,cx+r,cy-r),(cx-r,cy+r,cx+r,h),(0,cy-r,cx-r,cy+r),(cx+r,cy-r,w,cy+r)]
    X=[];U=[];masks=[];offset=[]
    for i,(l,b,x,y) in enumerate(rects):
        tile=im[b:y,l:x]
        if i:tile=cv.flip(tile,1);l=w-x
        try:a,u,m,_,gap=inspect(cv.cvtColor(tile,cv.COLOR_BGR2RGB))
        except ValueError as e:raise ValueError(f'View {i+1}: {e}')
        X.append(a*scale);U.append(u+np.float32([l,b]));masks.append(m);offset.append((l,b))
    flags=cv.CALIB_FIX_ASPECT_RATIO|cv.CALIB_FIX_PRINCIPAL_POINT|cv.CALIB_ZERO_TANGENT_DIST|cv.CALIB_FIX_K2|cv.CALIB_FIX_K3
    err,K,D,R,T=cv.calibrateCamera(X,U,(w,h),None,None,flags=flags)
    require(err<1.8,'Mirror calibration failed')
    views=[]
    for i,(r,t,m,(l,b)) in enumerate(zip(R,T,masks,offset)):
        rms=np.sqrt(np.mean(np.sum((cv.projectPoints(X[i],r,t,K,D)[0].reshape(-1,2)-U[i])**2,axis=1)))
        rot=cv.Rodrigues(r)[0]
        x,y,z=(-rot.T@t).ravel()
        angle=np.degrees(np.arctan2(x,y))%360
        elev=np.degrees(np.arctan2(z,np.hypot(x,y)))
        require(rms<2 and (elev>75 if not i else 2<elev<28),'Mirror pose or marker mismatch')
        k=K.copy();k[:2,2]-=[l,b]
        views.append((f'M{i+1}',k@np.column_stack((rot,t)),cv.undistort(m*255,k,D)>110,angle,elev,float(rms)))
    return views,dict(K=K.tolist(),distortion=D.tolist(),rms_px=err,warnings=[]),cv.resize(im,(960,720))
