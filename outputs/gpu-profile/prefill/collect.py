"""Capture a newly evaluated suffix after a restored long prefix."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import URLError

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--window',type=int,required=True,choices=[64,128])
for k in ('launcher','fixture','interposer','states','out'):
    p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--mode',type=int,default=0)
p.add_argument('--port',type=int,default=18758)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(a.fixture.resolve()))
from fixture import snapshot
text=snapshot(*( (658,310) if a.window==64 else (1324,453) ))
target=63200 if a.window==64 else 128000
suffix='\n'.join(f'Ticket {i:03d} refers to ledger row {i*3:04d}.' for i in range(90))
messages=[{'role':'user','content':text},{'role':'assistant','content':'READY'},{'role':'user','content':suffix+'\nWhich row does the last ticket refer to?'}]
gate=(a.out/'gate').resolve()
events=(a.out/'events.tsv').resolve()
env={**os.environ,'LD_PRELOAD':str(a.interposer.resolve()),'PREFILL_TRACE_FILE':str(events),'PREFILL_TRACE_GATE':str(gate),
     'GGML_RDNA3_PREFILL':str(a.mode),'GGML_CUDA_DISABLE_GRAPHS':'1'}
def post(path, payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    return json.load(urlopen(Request(f'http://127.0.0.1:{a.port}/'+path,data,{'Content-Type':'application/json'}),timeout=360))
with (a.out/'server.log').open('w') as log:
    proc=subprocess.Popen([a.launcher.resolve(),'--ctx-size',str(a.window*1024),'--port',str(a.port),'--slot-save-path',str(a.states.resolve())],env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if proc.poll() is not None: raise RuntimeError('server stopped')
            try:
                if post('health')['status']=='ok':break
            except URLError:pass
            time.sleep(.2)
        else: raise TimeoutError('server startup')
        results=[]
        for traced in (False,True):
            post('slots/0?action=erase',{})
            restored=post('slots/0?action=restore',{'filename':f'{target}.bin'})
            if traced:gate.touch()
            try:
                r=post('v1/chat/completions',{'messages':messages,'temperature':0,'seed':42,'max_tokens':1,'cache_prompt':True,
                                               'chat_template_kwargs':{'enable_thinking':False}})
            finally:
                if traced:gate.unlink(missing_ok=True)
            t=r['timings']
            assert t['cache_n']>=target-16 and 768<=t['prompt_n']<2500 and t['predicted_n']==1,t
            results.append(dict(traced=traced,timings=t,restored=restored,output=r['choices'][0]['message']['content']))
        assert events.stat().st_size>10000
        (a.out/'run.json').write_text(json.dumps(dict(window=a.window,mode=a.mode,prefix_sha256=hashlib.sha256(text.encode()).hexdigest(),suffix_sha256=hashlib.sha256(messages[-1]['content'].encode()).hexdigest(),runs=results),indent=2)+'\n')
    finally:
        if proc.poll() is None:proc.terminate()
        proc.wait(timeout=30)
