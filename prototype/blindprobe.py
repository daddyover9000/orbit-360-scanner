"""Diagnostic only: calibrated three-view patch-depth evidence. Never carve or certify."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy import ndimage as nd
from PIL import Image
def probe(info,rgb):
    if info.get('aperture_views'):return {'state':'through rays separately estimated'}
    s=info.get('support')
    if not s or not s.get('consistent') or not all(n in info['views'] for n in ('V0','V1','V7')):return {'state':'insufficient camera geometry'}
    names=['V0','V1','V7'];K=np.asarray(info['K']);D=np.asarray(info['distortion']);h=float(s['height'])
    lo=np.asarray(s['low'])[:2]+2;hi=np.asarray(s['high'])[:2]-2
    step=.20;x,y=np.meshgrid(np.arange(lo[0],hi[0],step),np.arange(lo[1],hi[1],step),indexing='ij')
    if min(x.shape)<20:return {'state':'undersized surface'}
    ims=[cv.undistort(cv.cvtColor(rgb(n),cv.COLOR_RGB2GRAY),K,D).astype('f') for n in names]
    Ps=[np.asarray(info['views'][n]['projection']) for n in names]
    def sample(z):
        ans=[]
        for P,im in zip(Ps,ims):
            q=[x*row[0]+y*row[1]+z*row[2]+row[3] for row in P]
            ans.append(cv.remap(im,(q[0]/q[2]).astype('f'),(q[1]/q[2]).astype('f'),cv.INTER_LINEAR))
        return ans
    top=sample(h);body=[np.median(m) for m in top]
    dark=[(m<.63*b) for m,b in zip(top,body)]
    mask=nd.binary_opening(nd.gaussian_filter(np.asarray(dark,dtype=float).mean(0),1.2)>.50,iterations=2)
    labs,count=nd.label(mask);sizes=np.bincount(labs.ravel())[1:]
    if not len(sizes) or sizes.max()*step**2<5:return {'state':'no corroborated dark pocket candidate'}
    core=labs==(1+sizes.argmax());core=nd.binary_erosion(core,iterations=3)
    if core.sum()<20:return {'state':'dark patch too small for depth'}
    zgrid=np.arange(1.,h-.75,.25);scores=[]
    def mean(f):return cv.blur(f,(7,7))
    for z in zgrid:
        im=sample(z);mus=[mean(m) for m in im];std=[np.maximum(mean(m*m)-u*u,0)**.5 for m,u in zip(im,mus)]
        pair=[]
        for k in (1,2):
            corr=(mean(im[0]*im[k])-mus[0]*mus[k])/np.maximum(std[0]*std[k],.01)
            valid=(std[0]>4)&(std[k]>4)&(np.abs(mus[0]-mus[k])<35)
            pair.append(np.where(valid,corr,-1))
        scores.append(pair)
    q=np.array(scores);valid_one=q.argmax(0);best=q.max(0)
    ind=np.arange(len(zgrid))[:,None,None,None]
    alt=np.where(np.abs(ind-valid_one)>3,q,-1).max(0)
    good=((best>=.80)&((best-alt)>=.12)).all(0)&(abs(valid_one[0]-valid_one[1])<=2)&core
    gs,n=nd.label(good);gsize=np.bincount(gs.ravel())[1:]
    return {'state':'dark patch (paint or cavity); depth not certified','area_mm2':float(core.sum()*step**2),'supports':int(good.sum()),'largest_patch_cells':int(gsize.max()) if len(gsize) else 0,'median_depth_mm':float(h-np.median(zgrid[valid_one[0][good]])) if good.sum()>=25 else None,'action':'Capture a closer calibrated angled view of distinguishable floor texture; if unseen or textureless measure depth directly. Never infer a cavity from darkness.'}
