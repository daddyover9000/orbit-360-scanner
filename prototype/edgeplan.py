def stations(bounds):
 (xlo,ylo,_),(xhi,yhi,zhi)=bounds
 z=max(51,round(zhi))
 return [[round(xlo),300,z],[300,round(ylo),z],[round(xhi),-300,134],[-300,round(yhi),134]]
