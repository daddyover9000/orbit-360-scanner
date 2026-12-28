from planner import plan
from engine import *
def second(files,scale):
 front='D1' if 'D1' in files else 'B1'
 q=plan({n:files[n] for n in (front,'B7')},scale)
 high='C10' if q['station']=='D4' else 'C2'
 return [q['station'],high,'D7',('D10' if high=='C10' else 'D4')]+(['A3','A9'] if q['risk'] else [])
def third(files,scale):
 q=plan(files,scale)
 return ['V0']+(['V1','V7'] if q['mm'][0]>=q['mm'][1] else ['V4','V10'])
def route(files,scale):
 first=['B1' if 'B1' in files and 'D1' not in files else 'D1','B7']
 if set(first)-set(files):return 1,first
 b=second(files,scale)
 if set(b)-set(files):return 2,b
 c=third({n:files[n] for n in first+b},scale)
 require(set(files)<=set(first+b+c),'Unexpected station. Start a fresh project or remove extra shots.')
 return (3,c) if set(c)-set(files) else (4,[])
