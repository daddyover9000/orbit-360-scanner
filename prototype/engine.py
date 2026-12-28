from board import cv,np,a,dic,tags
from skimage.measure import marching_cubes
import trimesh
from scipy.ndimage import binary_fill_holes
from PIL import Image, ImageOps
import io

def require(ok,msg):
    if not ok: raise ValueError(msg)

def decode(data):
    with Image.open(io.BytesIO(data)) as src:
        require(src.width*src.height<=52000000,'Use normal resolution, under 52 MP')
        require(src.format in ('JPEG','PNG'),'Use JPG or PNG')
        src.draft('RGB',(2560,1920))
        im=ImageOps.exif_transpose(src).convert('RGB')
        require(im.width>im.height and im.width>=960,'Use landscape, at least 960 px wide')
        im.thumbnail((2560,2560))
        return np.asarray(im)

def inspect(im):
    g=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    require(cv.Laplacian(g,cv.CV_32F).var()>35,'Blur or blank frame. Refocus and steady the phone')
    params=a.DetectorParameters()
    params.cornerRefinementMethod=a.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize=3
    corners,ids,_=a.ArucoDetector(dic,params).detectMarkers(g)
    require(ids is not None and len(ids)>=4,'Show at least four clear board markers. Raise lens if too shallow')
    ids=ids.ravel()
    known=[(i,c) for i,c in zip(ids,corners) if i in tags]
    unknown=[c for i,c in zip(ids,corners) if i not in tags]
    require(len(known)>=4 and len({i for i,c in known})==len(known),'Wrong or repeated board marker')
    xyz=np.vstack([tags[i] for i,c in known])
    uv=np.vstack([c for i,c in known]).reshape(-1,2)
    H,good=cv.findHomography(xyz[:,:2],uv,cv.RANSAC,2.5)
    require(good is not None and good.sum()>=14,"Inconsistent tag geometry. Raise camera or flatten board")
    if unknown:
        # A dark shape can accidentally decode as an unrelated marker. Ignore only
        # detections centered inside the empty object region, never around the board tags.
        centers=np.array([c.reshape(-1,2).mean(0) for c in unknown],dtype='float32')
        projected=cv.perspectiveTransform(centers[None],np.linalg.inv(H))[0]
        require(np.all(np.linalg.norm(projected,axis=1)<34),'Unrecognized marker outside object region')
    xyz,uv=xyz[good.ravel()>0],uv[good.ravel()>0]
    require(min(np.ptp(xyz,axis=0)[:2])>75,'Show markers across both axes')
    require(np.percentile(g,85)>145,'Too dark. Use diffuse light')
    # White or grey background and a richly colored subject
    h,s,v=cv.split(cv.cvtColor(im,cv.COLOR_RGB2HSV))
    raw=np.uint8((s>76)&(v>42))*255
    k=np.ones((3,3),np.uint8)
    raw=cv.morphologyEx(cv.morphologyEx(raw,cv.MORPH_OPEN,k),cv.MORPH_CLOSE,k)
    n,labels,stats,_=cv.connectedComponentsWithStats(raw)
    require(n>1,'No colored subject. Use a saturated matte object')
    j=1+stats[1:,4].argmax()
    x,y,w,t,area=stats[j]
    require(.002<area/g.size<.28 and area>.86*cv.countNonZero(raw),'Background leakage or weak subject. Remove colored clutter')
    require(min(x,y,g.shape[1]-x-w,g.shape[0]-y-t)>4,'Subject touches frame')
    component=labels==j
    filled=binary_fill_holes(component)
    gap=float((filled & ~component).sum()/filled.sum())
    require(gap<.48,"Too much internal background. Change lighting or object")
    mask=cv.erode(np.uint8(filled),cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
    require(mask.any(),"Subject too thin for color segmentation")
    return xyz,uv,mask,float(np.median(v[component])),gap

def solve(items,scale,planning=False):
    from guide import suggest
    if not planning:require(len(items)>=4,suggest(list(items)))
    names=list(items)
    require(any(n[0] in "BC" for n in names),"Missing higher views. Add B and C")
    X,U,M,L,G=zip(*items.values())
    X=[x*scale for x in X]
    H,W=M[0].shape
    require(all(m.shape==(H,W) for m in M),'Keep one landscape aspect ratio')
    require(max(L)-min(L)<90,'Exposure varies too much. Lock exposure')
    flags=cv.CALIB_FIX_K3|cv.CALIB_ZERO_TANGENT_DIST|cv.CALIB_FIX_ASPECT_RATIO|cv.CALIB_USE_LU
    if len(items)<8:flags|=cv.CALIB_FIX_PRINCIPAL_POINT|cv.CALIB_FIX_K2
    err,K,D,R,T=cv.calibrateCamera(X,list(U),(W,H),None,None,flags=flags)
    require(np.isfinite(err) and err<1.6 and .38*W<K[0,0]<2*W and abs(K[0,2]-W/2)<.14*W and abs(K[1,2]-H/2)<.14*H,
            f'Unstable calibration (RMS {err:.2f} px). Use varied tilts, flat board and same lens')
    views=[]
    for name,x,u,m,r,t in zip(names,X,U,M,R,T):
        delta=cv.projectPoints(x,r,t,K,D)[0].reshape(-1,2)-u
        rms=np.sqrt((delta**2).sum(1).mean())
        require(rms<2 and np.max(abs(delta))<5,f'{name} marker mismatch. Flatten sheet and refocus')
        rot=cv.Rodrigues(r)[0]
        cx,cy,cz=(-rot.T@t).ravel()
        radius=np.hypot(cx,cy)
        angle=np.degrees(np.arctan2(cx,cy))%360
        elev=np.degrees(np.arctan2(cz-25,radius))
        if name.startswith('V'):
            require(190<cz<275 and (radius<12 if name=='V0' else 38<radius<74 and abs((angle-30*(int(name[1:])-1)+180)%360-180)<15),'Wrong overhead position. Check V station.')
        else:
            require(205<radius<395 and 0<elev<72,f'{name} misplaced. Check height and 300 mm radius')
            expected=dict(A=20,B=40,C=60,D=5,E=5 if name in ("E1","E2") else 20)[name[0]]
            target={"E1":0,"E2":90,"E3":180,"E4":270}.get(name,30*(int(name[1:])-1))
            require(abs(elev-expected)<11 and abs((angle-target+180)%360-180)<13,
                    f'{name} wrong station. Saw {angle:.0f} degrees clockwise, tilt {elev:.0f}')
        views.append((name,K@np.column_stack((rot,t)),cv.undistort(m*255,K,D)>110,angle,elev,rms))
    low=sorted(v[3] for v in views if v[4]<30)
    high=sorted(v[3] for v in views if v[4]>32)
    if not planning:require(len(low)>=2 and high and max(np.diff(sorted(low+high)+[min(low+high)+360]))<159,'Cover additional sides. '+suggest(names))
    return views,dict(rms_px=err,K=K.tolist(),distortion=D.tolist(),board_factor=scale,filled_fractions=dict(zip(names,G)),
        warnings=(["Outer envelope only. Dark gaps or openings were filled. Cavity depth and material volume are unknown."] if max(G)>.012 else [])+
        ([] if all(n in names for n in ["D1","D4","D7","D10"]) else ["Rough preview. Add D1, D4, D7 and D10 for the 28-view trial."]))

def project(p,P,m):
    q=p@P[:,:3].T+P[:,3]
    x,y=np.rint(q[:,:2]/q[:,2:]).astype(int).T
    valid=(x>=0)&(x<m.shape[1])&(y>=0)&(y<m.shape[0])
    return x[valid],y[valid],valid

def carve(views,info,rgb,items):
    free={}
    if 'V0' in items and rgb is not None:
        from apertures import proposals
        free=proposals(views,info,rgb)
        # Never certify these voids; they are only jointly observed lines of sight.
        info['aperture_views']={n:int(m.sum()) for n,m in free.items()}
        views=[(n,P,m&~free[n],*rest) if n in free else (n,P,m,*rest) for n,P,m,*rest in views]
    # Port of the original projection-mask intersection, retaining metric voxel centers.
    shape=(152,152,160)
    step=.5
    origin=np.array([-38,-38,0],np.float32)
    p=(np.indices(shape,dtype=np.float32).reshape(3,-1).T+.5)*step+origin
    active=np.arange(len(p),dtype=np.int32)
    for name,P,m,*_ in views:
        keep=[]
        for block in np.array_split(active,1+len(active)//50000):
            x,y,v=project(p[block],P,m)
            keep.append(block[v][m[y,x]])
        active=np.concatenate(keep)
        require(len(active)>150,'Hull collapsed. Check masks, subject motion and lens')
    occ=np.zeros(shape,bool)
    occ.flat[active]=True
    require(occ[:,:,0].any() and not any(b.any() for b in [occ[[0,-1]],occ[:,[0,-1]],occ[:,:,-1]]),'Floating or cropped model. Recenter on board')
    info['views']={}
    for name,P,m,az,el,rms in views:
        x,y,_=project(p[active],P,m)
        shadow=np.zeros_like(m,np.uint8)
        shadow[y,x]=1
        rad=max(1,round(step*P[0,:3].dot(P[0,:3])**.5/P[2,3]*.8))
        shadow=cv.dilate(shadow,np.ones((2*rad+1,)*2,np.uint8)).astype(bool)
        iou=float((shadow&m).sum()/(shadow|m).sum())
        require(iou>.78,f'{name} silhouette agreement {iou:.0%}. Check motion, holes, shadows or clutter across all views')
        info['views'][name]=dict(azimuth=az,elevation=el,rms_px=float(rms),iou=iou,projection=P.tolist())
    initial=np.argwhere(occ)
    from edgeplan import stations
    bounds=np.stack([initial.min(0),initial.max(0)+1])*.5+origin
    info['edge_plan']=stations(bounds)
    from stereo import recover
    if any(n.startswith("T") for n in items) or sum(n.startswith("C") for n in items)>=5:
        occ=recover(occ,info,views,rgb,items)
    else:
        info["stereo"]={"depth_mm":None}
    from guide import suggest
    if 'V0' in items:
        info['next']='Stop. Hidden geometry unknown. Check all fits independently.'
    elif any(n.startswith("E") for n in items):
        info['next']='Inspect the edge views and check local features independently.'
    else:
        info["next"]=suggest([v[0] for v in views],info["views"])
    if set(items)=={"D1","D4","B7","C10"}:
        info["next"]="Optional E1–E4 lens coordinates in mm, X right, Y toward station 1, Z up. Save all four now. "+str(info["edge_plan"])
    info['warnings']=[w for w in info['warnings'] if not w.startswith('Rough preview')]
    info['warnings'].insert(0,'Unverified outer dimensions. '+info['next'])
    if rgb is not None and not any(n.startswith('T') for n in items) and info['stereo']['depth_mm'] is None:
        from continuous import refine
        phi=refine(occ,views,info,rgb)
        if 'V0' in items:
            from support import estimate
            s=info['support']=estimate(views,info,rgb)
            if s and s['consistent']:
                for a in range(3):
                    axis=(np.arange(shape[a])+.5)*step+origin[a]
                    dist=(np.minimum(axis-s['low'][a],s['high'][a]-axis) if a<2 else s['height']-axis)
                    dims=[1,1,1];dims[a]=-1
                    np.minimum(phi,dist.reshape(dims),out=phi)
            else:info['warnings'].append('Views disagree on surface height. Do not use these spans for fit.')
        from profilefit import refine as fit_profile
        fit_profile(phi,views,info,rgb,free)
        if 'V0' in items and not free:
            from blindprobe import probe
            info['blind_depth_diagnostic']=probe(info,rgb)
            if info['blind_depth_diagnostic'].get('action'):
                info['warnings'].append(info['blind_depth_diagnostic']['action'])
        buf=np.pad(phi,1,constant_values=-1.)
        buf[:,:,0]=-.25
        v,f,_,_=marching_cubes(buf,0.,allow_degenerate=False)
    else:
        v,f,_,_=marching_cubes(np.pad(occ,1).astype('f'),.5,allow_degenerate=False)
    from rim import measure
    info['visible_rims']=measure(views,info,rgb,free) if rgb is not None else []
    mesh=trimesh.Trimesh((v-.5)*step+origin,f)
    mesh.fix_normals()
    if free and mesh.is_volume and mesh.body_count>1:
        # A carved zero-level set can leave numerical micro-islands. Never discard a real part.
        parts=sorted(mesh.split(only_watertight=False),key=lambda p:abs(p.volume),reverse=True)
        debris=sum(abs(p.volume) for p in parts[1:])
        if parts[0].is_volume and all(p.is_volume and max(p.extents[:2])<1.0 and p.extents[2]<2.0 for p in parts[1:]) and debris<.5 and debris<abs(parts[0].volume)*1e-4:
            mesh=parts[0];info['micro_islands_removed_mm3']=debris
            info['warnings'].append('Removed detached sub-mm-thick preview fragments under single-solid assumption; hole accuracy remains unverified.')
    require(mesh.is_volume and mesh.body_count==1,'Disconnected or invalid hull. Check masks')
    info['certified']=False
    info['mm']=mesh.extents.tolist()
    return mesh
