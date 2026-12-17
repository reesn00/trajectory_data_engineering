import json, os, sys, tempfile, uuid
from pathlib import Path
base = Path('outputs/hermes_p15_1')
p=next(Path("outputs/hermes_p15_retest/real13").glob("T012__*.json"))
run=json.loads(p.read_bytes())
url=run['visits'][0]['url']
assert run['task_id']=='T012' and url=="https://v.qq.com/x/cover/uiq0rxuywu508qr/o001241efrp.html"
sys.path.insert(0,os.environ['TRAJECTORY_HERMES_REPO'])
sys.path.insert(0,str(Path('outputs/hermes_p0/home/plugins').resolve()))
with tempfile.TemporaryDirectory() as home:
 os.environ['HERMES_HOME']=home
 os.environ['CAMOFOX_URL']='http://127.0.0.1:19377'
 from camofox import camofox_tools as browser
 from trajectory_pipeline.executor.hermes_player import PlayerSession
 uid='t012-'+uuid.uuid4().hex
 player=PlayerSession(dict(url=url,title=run['title'],hosts=['v.qq.com'],excluded=[],steps=2,seconds=120,wait_s=65),uid)
 player.browser=browser
 def save(*args):
  e=player.evidence
  report=dict(task='T012',execution=player.stats,error=e.get('error'),closed=player.closed,
              observations={k:{field:v.get(field) for field in ('page_title','video_tag_count','iframe_count')} for k,v in e.items() if k in ('initial','blocked','final')})
  (base/'player.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
 player.checkpoint=save
 try:
  for action in ('inspect','verify'):
   result=json.loads(player.handle(dict(action=action),task_id=uid))
   print(action,{k:result.get(k) for k in ('title','verified','access','error')},flush=True)
   if player.closed or not result.get('videos'):break
 finally:
  save()
  browser.cleanup_task(uid)
