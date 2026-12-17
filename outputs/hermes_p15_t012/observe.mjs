import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {writeFileSync} from 'node:fs';
const req=createRequire(process.env.APPDATA+'/npm/node_modules/@askjo/camofox-browser/server.js');
const {firefox}=req('playwright-core');
const {launchOptions}=await import(pathToFileURL(req.resolve('camoufox-js')));
const b=await firefox.launch(await launchOptions({os:'windows',headless:true,humanize:true,enable_cache:true,geoip:false}));
const rows=[],events=[],start=Date.now(),ms=()=>Date.now()-start;
const msg=t=>t.replace(/https?:\/\/[^\s"']+/g,'[url]').replace(/[a-zA-Z0-9_-]{32,}/g,'[id]').slice(0,180);
try{
 const c=await b.newContext({viewport:null}),p=await c.newPage();
 const log=(kind,val)=>events.push({ms:ms(),kind,val});
 p.on('pageerror',e=>log('exception',msg(e.message)));
 p.on('console',m=>{if(m.type()==='error'||(m.type()==='warning'&&/player|media|codec|video|txp/i.test(m.text())))log(m.type(),msg(m.text()))});
 const request=(r,status)=>{let u=new URL(r.url());if(!u.hostname)return;
 const type=r.resourceType();
 if(['image','font','stylesheet'].includes(type))return;
 log(type,[u.hostname,u.pathname.split('/').filter(Boolean).slice(-1).join('').replace(/[a-zA-Z0-9_-]{24,}/g,'[id]').slice(0,65),status])};
 p.on('requestfailed',r=>request(r,r.failure()?.errorText));
 p.on('response',r=>request(r.request(),r.status()));
 await p.goto('https://v.qq.com/x/cover/uiq0rxuywu508qr/o001241efrp.html',{waitUntil:'domcontentloaded',timeout:60000});
 for (const delay of [2000,4000,6000,12000,12000]){
 await p.waitForTimeout(delay);
 if (new URL(p.url()).hostname!=='v.qq.com')break;
 const row=await p.evaluate(()=>{const root=document.querySelector('#main-player');return {title:document.title,visible:document.visibilityState,focus:document.hasFocus(),html:root?[...root.querySelectorAll('*')].slice(0,100).map(n=>[n.localName,String(n.className).slice(0,60),n.title,n.getAttribute('aria-label')]):[],text:root?.innerText.slice(0,180),hit:document.elementsFromPoint(440,300).map(n=>n.localName+'.'+n.className),videos:document.querySelectorAll('video').length,mediaSource:typeof MediaSource,mp4:document.createElement('video').canPlayType('video/mp4; codecs="avc1.42E01E"')}});
 rows.push({...row,ms:ms()}); console.log(ms(),row.title,row.videos,row.text);
 writeFileSync(new URL('diagnostic.json',import.meta.url),JSON.stringify({rows,events},null,2));
 }
}finally{await b.close()}
