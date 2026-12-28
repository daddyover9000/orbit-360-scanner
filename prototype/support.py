from engine import *
from skimage.measure import find_contours
def estimate(views,info,rgb):
 K,D=np.array(info['K']),np.array(info['distortion'])
 data={}
 for n,P,m,*_ in views:
  if n[0] not in 'DV':continue
  im=cv.undistort(rgb(n),K,D)
  y,x=np.where(m)
  t,l=y.min()-8,x.min()-8
  c=np.ptp(im[t:y.max()+9,l:x.max()+9],axis=2)
  level=np.median(np.ptp(im[m],axis=1))*.5
  contours=find_contours(c,level)
  if not contours:return None
  curve=max(contours,key=len)[:,::-1]+[l,t]
  data[n]=(P,curve)
 P0,top=data['V0']
 def world(z):
  H=P0[:,[0,1,3]].copy();H[:,2]+=P0[:,2]*z
  return cv.perspectiveTransform(top[None],np.linalg.inv(H))[0]
 heights={}
 for n,(P,curve) in data.items():
  if n=='V0':continue
  if n.startswith('D'):u=np.array([0.,-1.])
  else:
   q=P[:,3];r=q+P[:,2]*15
   u=r[:2]/r[2]-q[:2]/q[2];u/=np.linalg.norm(u)
  bound=np.max(curve@u)
  lo,hi=0.,80.
  for k in range(15):
   z=(lo+hi)/2
   p=world(z)@P[:,:2].T+P[:,2]*z+P[:,3]
   if np.max((p[:,:2]@u)/p[:,2])<bound:lo=z
   else:hi=z
  heights[n]=z
 side=[z for n,z in heights.items() if n[0]=='D']
 pair=[z for n,z in heights.items() if n[0]=='V']
 if len(side)<(3 if any(n=="B1" for n,*_ in views) else 4) or len(pair)<2:return None
 z=float(np.median(side+pair));xy=world(z)
 ok=np.ptp(side)<.65 and max(abs(np.array(pair)-z))<1.3
 return dict(heights=heights,consistent=bool(ok),low=xy.min(0).tolist(),high=xy.max(0).tolist(),height=z)
