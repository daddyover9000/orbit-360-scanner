"""Fixed physical board coordinates (mm); not target dimensions or geometry."""
import numpy as np

def dots():
    out=[]
    for i in range(-12,13):
      for j in range(-12,13):
        # Deterministic nonperiodic offsets; retain a sparse, non-ambiguous pattern.
        k=(i+29)*7919+(j+31)*104729
        x=i*2.5+(((k*37)%101)/100-.5)*.65
        y=j*2.5+(((k*53)%97)/96-.5)*.65
        if x*x+y*y<31*31 and k%7!=0:out.append((x,y,.53+((k*19)%9)*.015))
    return np.array(out,dtype='float64')
