import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {writeFileSync} from 'node:fs';
const req=createRequire(process.env.APPDATA+'/npm/node_modules/@askjo/camofox-browser/server.js');
const {firefox}=req('playwright-core');
const {launchOptions}=await import(pathToFileURL(req.resolve('camoufox-js')));
const b=await firefox.launch(await launchOptions({os:'windows',headless:true,humanize:true,enable_cache:true,geoip:false}));

const results=[];
try {
 const c=await b.newContext(),p=await c.newPage();
 await p.setContent('<title>test</title>');
 for (const phase of ['blank','local','other_origin','closed']) {
   let server;
   if(phase==='other_origin')await p.goto('about:blank');
   if(phase==='closed')await p.close();
   if(phase==='local'){
    const {createServer}=await import('node:http');
    server=createServer((_,res)=>{res.setHeader('Content-Type','text/html');res.end('<title>Local diagnostic</title>')});
    await new Promise(r=>server.listen(0,'127.0.0.1',r));
    await p.goto('http://127.0.0.1:'+server.address().port);
    await p.evaluate(()=>localStorage.setItem('probe','local-only'));
   }
   try{
    for(const indexedDB of [false,true]) {
     try{const state=await c.storageState({indexedDB});results.push({phase,indexedDB,status:'ok',origins:state.origins.length})}
     catch(e){results.push({phase,indexedDB,status:e.message.includes('bypassServiceWorker')?'bypassServiceWorker unsupported':'error'})}
    }
   }finally{if(server)server.close()}
 }
 console.log(results);writeFileSync(new URL('storage.json',import.meta.url),JSON.stringify(results,null,2))
}finally{await b.close()}
