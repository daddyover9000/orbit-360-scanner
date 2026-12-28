import numpy as np
order='D1 D4 B7 C10 D7 D10 A3 A9 A6 A12 C2 C6 B3 B11 C4 C8 A1 A4 A7 A10 A2 A5 A8 A11 B1 B5 B9 C12'.split()
def suggest(names,views=None):
    if 'M1' in names:return 'One exposure, five views. Check each reflection. Hidden geometry remains unknown.'
    missing=[n for n in order if n not in names]
    if not missing:return 'All regular stations filled. Additional silhouettes cannot verify hidden features.'
    if len(names)<4:return 'Next '+missing[0]+' • add depth and tilt coverage. Four views minimum for a preview.'
    def direction(n):
        a,e=np.radians([30*(int(n[1:])-1),dict(A=20,B=40,C=60,D=5)[n[0]]])
        return np.array([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e)])
    if views:
        # Rank unexplored viewing directions near poorly supported silhouettes.
        vectors=np.array([direction(n) for n in views])
        losses=np.array([1-v['iou'] for v in views.values()])
        def gain(n):
            similarity=vectors@direction(n)
            return (1-max(similarity))*(1+5*losses[similarity.argmax()]) + (.26 if n[0]=='D' else 0)
        opt=max(missing,key=gain)
        return 'Optional next '+opt+' • test another direction. Compare changes and verify critical dimensions with calipers.'
    return 'Build preview now, or add '+missing[0]+'.'
