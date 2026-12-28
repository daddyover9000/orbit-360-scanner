from board import np,cv
from scipy import ndimage as nd

def recover(occ,info,views,rgb,items):
    K=np.array(info['K'])
    D=np.array(info['distortion'])
    cams={n:P for n,P,*_ in views if n.startswith('C')}
    high=[n for n in items if n.startswith('T')]
    if high:
        if len(high)!=9:raise ValueError('Use T1 overhead plus all eight tilted views')
        cams={}
        for n in high:
            X,u=items[n][:2]
            X=X*info['board_factor']
            ok,r,t=cv.solvePnP(X,u,K,D)
            err=np.sqrt(((cv.projectPoints(X,r,t,K,D)[0].reshape(-1,2)-u)**2).sum(1).mean())
            R=cv.Rodrigues(r)[0]
            x,y,z=(-R.T@t).ravel()
            i=int(n[1:])-1
            a=(i-1)*np.pi/4
            target=np.array([52*np.sin(a),52*np.cos(a)]) if i else np.zeros(2)
            if not ok or err>1.5 or np.linalg.norm([x,y]-target)>18 or abs(z-265)>35:
                raise ValueError(f'{n} check high camera position, lens and markers')
            cams[n]=K@np.column_stack([R,t])
    names=list(cams)
    gray=[cv.undistort(cv.cvtColor(rgb(n),cv.COLOR_RGB2GRAY),K,D).astype('f') for n in names]
    top=np.where(occ.any(2),occ.shape[2]-occ[:,:,::-1].argmax(2),0)*.5
    idx=np.argwhere(top>0)
    lo,hi=idx.min(0),idx.max(0)+1
    crop=tuple(slice(i,j) for i,j in zip(lo,hi))
    H=top[crop]
    xy=np.indices(H.shape,dtype='f')*.5+lo[:,None,None]*.5-37.75
    x,y=xy.astype('f')
    def mean(a):return cv.blur(a,(5,5))
    scores=[]
    for z in np.arange(.5,H.max()+1,.5):
        sides=[]
        for i,(im,P) in enumerate(zip(gray,cams.values())):
            def coord(row):return x*row[0]+y*row[1]+np.float32(z*row[2]+row[3])
            dep=coord(P[2])
            f=cv.remap(im,(coord(P[0])/dep).astype('f'),(coord(P[1])/dep).astype('f'),cv.INTER_LINEAR)
            m=mean(f)
            s=np.sqrt(np.maximum(mean(f*f)-m*m,0))
            valid=(s>9)&(f<244)&(f>22)&(m>32)&(m<230)
            if not i:
                ref,mu,std,good=f,m,s,valid
                continue
            ncc=(mean(ref*f)-mu*m)/np.maximum(std*s,.01)
            sides.append(np.where(valid&good&(abs(m-mu)<30),ncc,-1))
        scores.append([np.sort(side,axis=0)[-2] for side in (sides[::2],sides[1::2])])
    scores=np.asarray(scores)
    Z=np.arange(len(scores))[:,None,None,None]
    best=scores.argmax(0)
    peak=scores.max(0)
    alt=np.where(abs(Z-best)>4,scores,-1).max(0)
    supported=((peak>.78)&(peak-alt>.09)).all(0)&(abs(best[0]-best[1])<=2)
    floor=(best.mean(0)+1)*.5
    inside=nd.binary_erosion(H>0,iterations=4)
    mask=supported&inside&(H-floor>=5)&(floor>=1)
    # Only carve a connected patch with consistent measured neighbours.
    med=nd.median_filter(floor,size=3)
    mask&=(abs(med-floor)<1.25)
    labels,count=nd.label(mask)
    keep=np.flatnonzero(np.bincount(labels.ravel())>=48)
    mask&=np.isin(labels,keep[keep>0])
    summary=dict(views=names,supported=int((supported&inside).sum()),removed_columns=int(mask.sum()),depth_mm=None)
    info['stereo']=summary
    if mask.sum()<48:
        info['warnings'].append('Stereo abstained. No reliable depth patch. Outer envelope only.')
        return occ
    out=occ.copy()
    out[crop]&=~(mask[...,None]&((np.arange(occ.shape[2])+.5)*.5>floor[...,None]))
    summary['depth_mm']=float(np.median((H-floor)[mask]))
    summary['floor_z_mm']=float(np.median(floor[mask]))
    info["warnings"]=[w for w in info["warnings"] if not w.startswith("Outer envelope only.")]
    info['warnings'].append("Experimental RGB patch. Unknown regions remain filled. Do not use for capacity.")
    return out
