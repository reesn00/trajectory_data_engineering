import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {writeFileSync} from 'node:fs';
const req=createRequire(process.env.APPDATA+'/npm/node_modules/@askjo/camofox-browser/server.js');
const {firefox,chromium}=req('playwright-core');
const {launchOptions}=await import(pathToFileURL(req.resolve('camoufox-js')));
const engine=process.argv[2];
if(!['chrome','camoufox'].includes(engine)) throw Error('unknown engine');
const b=engine==='chrome'?await chromium.launch({channel:'chrome',headless:true}):await firefox.launch(await launchOptions({os:'windows',headless:true,humanize:true,enable_cache:true,geoip:false}));

const expr="(() => {\n  if (location.hostname !== 'v.qq.com' || !location.pathname.startsWith('/x/cover/')) return null;\n  const key = Symbol.for('trajectory.player.lifecycle.v1');\n  if (document[key]) return document[key]();\n  const ids = new WeakMap(), active = new Set(), events = [];\n  let counter = 0, dropped = 0;\n  const since = Math.round(performance.now());\n  function emit(video, kind) {\n    const state = ids.get(video);\n    const src = video.currentSrc || video.getAttribute('src') || '';\n    if (src !== state.src || video.srcObject !== state.stream) {\n      state.src = src;\n      state.stream = video.srcObject;\n      state.version++;\n    }\n    if (events.length === 64) { events.shift(); dropped++; }\n    events.push({ms:Math.round(performance.now()), id:state.id, kind,\n      source:src || video.srcObject ? state.version : 0,\n      ready:video.readyState, network:video.networkState, error:video.error?.code || 0,\n      position_ms:Math.round(video.currentTime * 1000) || 0});\n  }\n  function attach(v, kind) {\n    if (active.has(v)) return;\n    if (!ids.has(v)) ids.set(v, {id:++counter, version:0});\n    active.add(v);\n    emit(v, kind);\n  }\n  for (const v of document.querySelectorAll('#main-player video')) attach(v, 'observed');\n  const observer = new MutationObserver(records => {\n    for (const r of records) {\n      if (r.type === 'attributes') {\n        if (active.has(r.target)) emit(r.target, 'src');\n        continue;\n      }\n      for (const n of r.removedNodes) {\n        for (const v of active) if (n === v || n.contains(v)) {\n          emit(v, 'removed');\n          active.delete(v);\n        }\n      }\n      for (const n of r.addedNodes) {\n        if (n.nodeType !== 1) continue;\n        if (n.matches('video') && (n.closest('#main-player') || r.target.closest?.('#main-player')))\n          attach(n, 'added');\n        for (const v of n.querySelectorAll('video')) if (v.closest('#main-player')) attach(v, 'added');\n      }\n    }\n  });\n  observer.observe(document, {subtree:true, childList:true, attributes:true, attributeFilter:['src']});\n  for (const name of ['loadstart','loadedmetadata','canplay','playing','waiting','stalled',\n                      'pause','ended','abort','emptied','error','encrypted']) {\n    document.addEventListener(name, e => {\n      if (active.has(e.target)) emit(e.target, name);\n    }, true);\n  }\n  document[key] = () => ({since, dropped, events:events.slice()});\n  return document[key]();\n})()";
const out=[];
const url='https://v.qq.com/x/cover/uiq0rxuywu508qr/o001241efrp.html';
try {
 const empty=await b.newContext();
 await empty.newPage();
 let storage='ok';
 try {await empty.storageState()} catch(e){storage=e.message.includes('bypassServiceWorker')?'protocol_mismatch':'unavailable'}
 await empty.close();
 const ctx=await b.newContext({viewport:{width:1280,height:1040},locale:'zh-CN'}),p=await ctx.newPage();
 await p.addInitScript({content:'if (window===window.top) { '+expr+'; }'});
 let doc;
 p.on('console',m=>{
   const text=m.text(), code=text.match(/\[vinfo-fetch\].*?ret:\s*(-?\d+)/);
   const name=code?'vinfo_error':text.includes('without vinfoData')?'fallback_announced':null;
   if(name) doc.logs.push({time:Date.now(),name,code:code?Number(code[1]):null});
 });
 p.on('response',async response=>{
   const at=Date.now(), u=new URL(response.url()), dest=doc;
   if(response.request().resourceType()==='media')dest.mediaResponses++;
   if(!u.hostname.endsWith('.qq.com') || !/\/(vinfo_proxy|getinfo)$/i.test(u.pathname))return;
   const info={at,endpoint:u.pathname.slice(1),status:response.status()};
   dest.requests.push(info);
   try {
     const data=await response.json();
     const codes={};
     for (const k of ['ret','code','errCode','errcode','errno','status','errorCode'])
       if(/^-?\d{1,9}$/.test(String(data?.[k])))codes[k]=Number(data[k]);
     info.codes=codes;
     info.reason=['地域','地区','版权','海外','所在区域','当前区域','境外','下架','已过期','版权方','版权限制','未授权','暂不支持','无法播放','暂无版权','版权原因','登录','付费','会员','参数','限流','频繁','系统繁忙','播放失败','请求失败','重试','非法','签名','超时','服务异常','网络异常','访问限制','安全验证'].filter(t=>['msg','message','errMsg','errinfo','errmsg'].some(k=>typeof data?.[k]==='string'&&data[k].includes(t)));
   }catch{info.unreadable=true}
 });
 for (let i=0;i<1;i++){
   doc={task:'T012',url,engine,version:b.version(),storage,logs:[],requests:[],mediaResponses:0,checks:[]};out.push(doc);
   if(!i)await p.goto(url,{waitUntil:'domcontentloaded',timeout:60000});
   else await p.reload({waitUntil:'domcontentloaded',timeout:60000});
   if(p.url()!==url)throw Error('unexpected URL');
   for(const delay of [500,1500,3000,5000,5000,5000,5000]){
     await p.waitForTimeout(delay);

     const x=await p.evaluate('(()=>({ts:Date.now(),now:performance.now(),title:document.title,media:Array.from(document.querySelectorAll("#main-player video"),v=>({position:v.currentTime,duration:v.duration,ready:v.readyState,paused:v.paused,error:v.error?.code||0,frames:v.getVideoPlaybackQuality?.().totalVideoFrames})),count:document.querySelectorAll("#main-player video").length,root:!!document.querySelector("#main-player"),gate:/请输入验证码|安全验证|登录后观看|购买后观看|开通会员后观看|广告播放中/.test(document.body?.innerText||""),trace:'+expr+'}))()');
     doc.checks.push({ms:Math.round(x.now),title:x.title,media:x.media,root:x.root,count:x.count,gate:x.gate});
     doc.trace=x.trace;doc.epoch=Math.round(x.ts-x.now);
     writeFileSync(new URL(engine+'.json',import.meta.url),JSON.stringify(out,null,2));
     console.log(i,x.now,x.count,x.trace?.events.length,doc.requests.map(q=>q.codes));
   }
   if(doc.checks.some(x=>x.gate)||!doc.checks.at(-1).title.includes('功夫')||doc.checks.at(-1).count)break;
 }
} finally {await b.close()}
