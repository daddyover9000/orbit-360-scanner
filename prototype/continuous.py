from board import cv,np
from scipy.ndimage import binary_dilation,binary_erosion,binary_fill_holes
def silhouette(im,m,K,D,mode):
    y,x=np.where(m)
    l,t=max(0,x.min()-16),max(0,y.min()-16)
    r,b=min(m.shape[1],x.max()+17),min(m.shape[0],y.max()+17)
    q=np.float32([[1,0,-l],[0,1,-t],[0,0,1]])@K
    color=cv.undistort(im[t:b,l:r],q,D)
    old=m[t:b,l:r].astype('uint8')
    chroma=np.ptp(color,axis=2).astype('f')
    thresh=max(20.,.5*np.median(chroma[old>0]))
    near=cv.dilate(old,np.ones((7,7),np.uint8))
    filled=binary_fill_holes((chroma>=thresh)&(near!=0))
    deep=cv.erode(old,np.ones((5,5),np.uint8))
    inside=np.uint8(filled|(deep>0))
    # Do not heal an already corroborated empty region during subpixel refinement.
    empty=binary_fill_holes(old>0)&~(old>0)
    inside[empty]=0
    if mode=='binary': inside=old
    dist=cv.distanceTransform(inside,cv.DIST_L2,5)-cv.distanceTransform(1-inside,cv.DIST_L2,5)
    center=dist-.5*np.sign(dist)
    if mode!='binary':
        delta=np.clip(chroma/thresh-1,-1,1)
        band=(np.abs(dist)<1.1)&((delta>0)==(inside>0))
        center[band]=delta[band]*.9
    return center,l,t
def refine(occ,views,info,rgb,mode='continuous'):
    K,D=np.array(info['K']),np.array(info['distortion'])
    # Update a narrow band only. All exterior spans come from the exported mesh.
    halo=np.ones((3,3,3),bool)
    band=binary_dilation(occ,halo,iterations=2)&~binary_erosion(occ,halo,iterations=2)
    ij=np.argwhere(band)
    p=(ij.astype('f')+.5)*.5+np.float32([-38,-38,0])
    vals=np.full(len(ij),1.,dtype='f')
    for n,P,m,*_ in views:
        field,l,t=silhouette(rgb(n),m,K,D,mode)
        P=P.astype('f')
        for j in range(0,len(ij),30000):
            sl=slice(j,j+30000)
            v=p[sl]@P[:,:3].T+P[:,3]
            uv=v[:,:2]/v[:,2:]-np.float32([l,t])
            d=cv.remap(field,uv[:,None,:],None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=-5).ravel()
            vals[sl]=np.minimum(vals[sl],d*v[:,2]/K[0,0])
    phi=np.where(occ,np.float32(1),np.float32(-1))
    phi[band]=np.clip(vals,-1,1)
    phi[:,:,0]=np.minimum(phi[:,:,0],.25)
    info['band_nodes']=len(ij)
    return phi
