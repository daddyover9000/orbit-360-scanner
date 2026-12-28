let stream=null,token=0
const cam=$('feed'), tip=$('hint'), meter=$('progress')
function halt(){
 token++
 if(stream)stream.getTracks().forEach(t=>t.stop())
 stream=null;cam.srcObject=null;$('live').textContent='Start rear camera'
 for(const e of document.querySelectorAll('input,select,button'))e.disabled=false
}
function report(q){
 let n=q.shots[0],v=n&&n.startsWith('V'),a=v?56:300
 meter.textContent=done.length+' saved · '+(n?'Pass '+q.stage+' · '+q.shots.join(' → '):'Coverage complete · build preview')
 $('target').textContent=n?(n==='V0'?'Centered overhead · 230 mm high':n+' · '+a+' mm out · '+({D:51,A:134,B:277,C:545,V:230}[n[0]])+' mm high'):'Check the saved outlines'
}
$('live').onclick=async()=>{
 if(stream){halt();return}
 let run=++token
 try{
 if(!isSecureContext||!navigator.mediaDevices)throw Error('Camera requires HTTPS or localhost. Use USB localhost or Gallery.')
 if(!$('xx').value||!$('yy').value)throw Error('Enter both printed dimensions first.')
 let media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1920},height:{ideal:1440},aspectRatio:{ideal:4/3}}})
 if(token!==run){media.getTracks().forEach(t=>t.stop());return}
 stream=media;cam.srcObject=stream;await cam.play()
 $('live').textContent='Pause camera'
 for(const e of document.querySelectorAll('input,select,button'))if(e!==$('live'))e.disabled=true
 let c=document.createElement('canvas'),ctx=c.getContext('2d')
 while(run===token){
 let q=await(await api('batch',new URLSearchParams({x:$('xx').value,y:$('yy').value}))).json()
 if(run!==token)return
 report(q)
 if(!q.shots.length){tip.textContent='Done. No print certification.';break}
 select(q.shots[0]);await guide()
 while(run===token){
 await new Promise(r=>setTimeout(r,310))
 if(run!==token)return
 c.width=cam.videoWidth;c.height=cam.videoHeight;ctx.drawImage(cam,0,0)
 const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',.96))
 if(run!==token)return
 let f=new FormData()
 for(let [k,v] of Object.entries({x:$('xx').value,y:$('yy').value,slot:q.shots[0],stamp:Date.now(),frame:blob}))f.append(k,v)
 try{
 let r=await(await api('frame',f)).json()
 tip.textContent=r.message+' · '+r.corners+' corners · '+r.rms+' px'
 if(r.accepted){$('model').hidden=true;$('result').textContent='';await refresh();break}
 }catch(e){tip.textContent=e.message.slice(0,170)}
 }
 }
 }catch(e){tip.textContent=e.message}
 finally{if(token===run)halt()}
}
window.addEventListener('pagehide',halt)
document.addEventListener('visibilitychange',()=>{if(document.hidden)halt()})
