import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from flask import Flask,request,send_file,jsonify,abort
from pathlib import Path
import secrets,json,shutil,sys,socket,webbrowser
from engine import *
from guide import suggest
from optics import mirror
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=24*1024**2
root=Path('sessions').resolve()
key=secrets.token_hex(16)
slots=[a+str(i) for a in 'ABCD' for i in range(1,13) if a in 'AD' or i%2==(a=='B')]
slots+=["M1","V0","V1","V4","V7","V10"]
slots+=['E1','E2','E3','E4']
slots+=['T'+str(i) for i in range(1,10)]
@app.errorhandler(ValueError)
def retry(e):return str(e),400
@app.before_request
def check():
    if request.args.get('k')!=key:abort(403)
    if request.method=='POST' and request.headers.get('X-Orbit')!='1':abort(403)
@app.after_request
def private(r):
    r.headers['Cache-Control']='no-store'
    r.headers['Referrer-Policy']='no-referrer'
    return r
@app.get('/')
def home():return Path('ui.html').read_text().replace('SLOTS',json.dumps(slots))
@app.route('/<session>/<action>',methods=['GET','POST'])
def handle(session,action):
    require(session.isascii() and session.isalnum() and len(session)<=24,'Use letters and digits for project')
    d=root/session
    def photo(s):return d/(s+'.png')
    current=[s for s in slots if photo(s).exists()]
    if request.method=='GET':
        if action=='list':return jsonify(current)
        if action in ['model.stl','model.glb','report.json']+[s+'.jpg' for s in current] and (d/action).exists():
            return send_file(d/action,as_attachment=action.startswith('model'))
        abort(404)
    d.mkdir(exist_ok=True,parents=True)
    require(shutil.disk_usage(d).free>shutil.disk_usage(d).total*.2+150000000,'Free disk space first')
    def invalidate():
        for f in ['model.stl','model.glb','report.json']:(d/f).unlink(missing_ok=True)
    live=action=='frame'
    if live:
        from capture import evaluate
        from batch import route
        files={n:photo(n) for n in current}
        x,y=[float(request.form.get(i) or 0) for i in 'xy']
        require(max(abs(x-160),abs(y-160))<=1.6 and abs(x-y)<=.7,'Check both edges')
        stage,b=route(files,(x+y)/320)
        if stage==1 and 'D1' not in files and (d/'front_retry').exists():b=['B1','B7']
        action=request.form.get('slot')
        require(action==next((v for v in b if v not in current),None) and action in slots,'Refresh current station')
        im=decode(request.files['frame'].read())
        verdict=evaluate(im,action,files,(x+y)/320,d,int(request.form['stamp']))
        if not verdict['accepted']:return jsonify(verdict)
    if action=='batch':
        from batch import route
        x,y=[float(request.form.get(i) or 0) for i in 'xy']
        require(max(abs(x-160),abs(y-160))<=1.6 and abs(x-y)<=.7,'Check both 160 mm sides.')
        files={n:photo(n) for n in current}
        stage,b=route(files,(x+y)/320)
        # The user explicitly received a low-front quality rejection; offer a real higher station.
        if stage==1 and 'D1' not in files and (d/'front_retry').exists(): b=['B1','B7']
        return jsonify(stage=stage,shots=[n for n in b if n not in current],certified=False)
    if action=='plan':
        from planner import plan
        scale=1.
        if ('D1' in current or 'B1' in current) and 'B7' in current:
            x,y=[float(request.form.get(i) or 0) for i in 'xy']
            require(max(abs(x-160),abs(y-160))<=1.6 and abs(x-y)<=.7,'Check and enter both 160 mm edges, then refresh plan')
            scale=(x+y)/320
        return jsonify(plan({s:photo(s) for s in current},scale))
    if action=='build':
        x,y=[float(request.form.get(i) or 0) for i in 'xy']
        require(max(abs(x-160),abs(y-160))<=1.6 and abs(x-y)<=.7,'Reprint at actual size. Check both 160 mm edges')
        require(request.form.get('matte')=='yes','Use a matte opaque subject and check masks')
        kind=request.form.get("kind","general")
        if kind in ("block","round"):
            from known import fit
            require(request.form.get("confirmed")=="yes","Confirm the entire part is the selected solid, including the hidden side.")
            require(all(n[0] in 'AB' for n in current),'Use a fresh project with B3, optionally A2')
            mesh,info=fit({s:decode(photo(s).read_bytes()) for s in current},kind,(x+y)/320)
        elif 'M1' in current:
            require(len(current)==1,'Use a separate mirror project')
            views,info,_=mirror(photo('M1').read_bytes(),(x+y)/320)
            mesh=carve(views,info,None,{})
        else:
            items={s:inspect(decode(photo(s).read_bytes())) for s in current}
            views,info=solve({n:v for n,v in items.items() if n[0]!="T"},(x+y)/320)
            mesh=carve(views,info,lambda n:decode(photo(n).read_bytes()),items)
        mesh.export(d/'model.stl')
        mesh.apply_scale(.001)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        mesh.export(d/'model.glb')
        (d/'report.json').write_text(json.dumps(info,indent=2))
        return jsonify(info)
    require(action in slots,'Unknown slot')
    if request.args.get('remove'):
        invalidate()
        photo(action).unlink(missing_ok=True)
        (d/(action+'.jpg')).unlink(missing_ok=True)
        return 'Removed'
    if action=='M1':
        require(not set(current)-{'M1'},'Start an empty mirror project')
        data=request.get_data()
        _,_,preview=mirror(data,1.)
        invalidate()
        photo(action).write_bytes(data)
        cv.imwrite(str(d/'M1.jpg'),preview)
        return 'Five views found. Inspect each reflection.'
    require('M1' not in current,'Use a separate ordinary project')
    if not live:im=decode(request.get_data())
    try:
        X,U,m,_,gap=inspect(im)
    except ValueError as e:
        if action=='D1' and not photo('D1').exists() and ('weak subject' in str(e) or 'too thin' in str(e)):
            (d/'front_retry').write_text('B1')
            raise ValueError(str(e)+'. Try B1, the same front direction at 40° elevation. Do not relabel the failed image.')
        raise
    if action=='D1': (d/'front_retry').unlink(missing_ok=True)
    preview=im.copy()
    preview[m==0]//=3
    for p in U:cv.circle(preview,tuple(np.int32(p)),4,(100,255,120),-1)
    invalidate()
    for path,arr in [(d/(action+'.jpg'),preview),(photo(action),im)]:
        tmp=path.with_name('new'+path.suffix)
        require(cv.imwrite(str(tmp),arr[:,:,::-1]),'Could not save')
        tmp.replace(path)
    if live:return jsonify(verdict)
    return f'{len(X)} corners. Check bright silhouette and green corners.' + (' Enclosed gap filled. Only the outer envelope can be estimated.' if gap>.012 else '')
if __name__=='__main__':
    lan='--phone' in sys.argv
    url='http://127.0.0.1:8814/?k='+key
    if lan:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            s.connect(('192.168.1.1',80))
            print('Phone on trusted Wi-Fi only',url.replace('127.0.0.1',s.getsockname()[0]),flush=True)
    if '--test' not in sys.argv:webbrowser.open(url)
    print(url,flush=True)
    app.run(host='0.0.0.0' if lan else '127.0.0.1',port=8814,threaded=False)
