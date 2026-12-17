import json,time,uuid
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlsplit
from trajectory_pipeline.common.atomic import write_json_atomic

base=Path("outputs/hermes_p15_t012")
p=next(Path("outputs/hermes_p15_retest/real13").glob("T012__*.json"))
run=json.loads(p.read_bytes())
url=run['visits'][0]['url']
assert run['task_id']=='T012' and url=="https://v.qq.com/x/cover/uiq0rxuywu508qr/o001241efrp.html"
user='t012-'+uuid.uuid4().hex

def post(path,**args):
    body=json.dumps(dict(userId=user,**args)).encode()
    with urlopen(Request('http://127.0.0.1:19377'+path,body,{'Content-Type':'application/json'}),timeout=80) as response:
        return json.load(response)

expr="""JSON.stringify((()=>{
if(location.hostname!=='v.qq.com')return {outside:true};
const shape=n=>{let r=n.getBoundingClientRect(),c=getComputedStyle(n);
return {tag:n.localName,id:n.id,cls:String(n.className).slice(0,90),box:[r.x,r.y,r.width,r.height].map(Math.round),display:c.display,visibility:c.visibility,opacity:c.opacity}};
const frames=[],media=[],players=[],shadows=[],canvases=[];
function scan(root,where,depth){
 if(depth>5)return;
 for(const n of root.querySelectorAll('*')){
  if(n.shadowRoot){shadows.push(shape(n));scan(n.shadowRoot,where+'/shadow:'+n.localName,depth+1)}
  if(n.localName==='iframe'){
    let s='';try{s=new URL(n.src||'about:blank').origin}catch{}
    const d=n.contentDocument;
    frames.push({...shape(n),where,origin:s,accessible:!!d,video:d?.querySelectorAll('video').length});
    if(d)scan(d,where+'/frame:'+frames.length,depth+1)
  }
  if(n.localName==='canvas'&&n.getBoundingClientRect().width>100)canvases.push({...shape(n),where});
  if(n.localName==='video'||n.localName==='audio'){
   media.push({...shape(n),where,time:n.currentTime,duration:n.duration,ready:n.readyState,paused:n.paused,ended:n.ended,error:n.error?.code,source:!!(n.currentSrc||n.srcObject),frames:n.getVideoPlaybackQuality?.().totalVideoFrames})
  }
  if(players.length<14&&/player|txp-|video-container|video_wrap/i.test(n.id+' '+n.className+' '+n.localName)&&n.getBoundingClientRect().width>250)
     players.push({...shape(n),where,text:(n.innerText||'').trim().slice(0,160)})
 }
}
scan(document,'main',0);
return {title:document.title,state:document.readyState,ms:Math.round(performance.now()),origin:performance.timeOrigin,
viewport:[innerWidth,innerHeight],frames,media,players,shadows,canvases,body:document.body.innerText.slice(0,350)};
})())"""
start=time.monotonic()
tab=post('/tabs',url=url,listItemId=user)['tabId']
first=time.monotonic()
rows=[]
for target in (0,1,2,3,4,6,8,10,12,15,20,25,30,40,50,60):
    time.sleep(max(0,first+target-time.monotonic()))
    row=post('/tabs/'+tab+'/evaluate',expression=expr)['result']
    if isinstance(row,str): row=json.loads(row)
    assert not row.get('outside')
    row['elapsed']=round(time.monotonic()-first,2)
    rows.append(row)
    write_json_atomic(base/'timeline.json',dict(task='T012',url=url,navigation_s=round(first-start,2),rows=rows))
    print(row['elapsed'],row['title'][:15],len(row['frames']),len(row['players']),[(m['where'],round(m['time'],1),m['duration']) for m in row['media']],flush=True)
