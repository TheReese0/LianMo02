"""练模 2.1 · local Qwen SFT service. All UI requests use loopback and a per-session token."""
import csv
from environment import resolve_device, summary, installed_versions, preferred_device
import json, os, sys, gc, threading, time, math, random, secrets, hashlib, re, importlib.util, webbrowser
from pathlib import Path
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from copy import deepcopy
from tempfile import TemporaryDirectory

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1")
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
ROOT=Path(__file__).resolve().parent
RUNS=Path(os.environ.get("LIANMO_RUNS",str(ROOT/"runs"))).expanduser().resolve()
MODELS=("Qwen/Qwen2.5-0.5B-Instruct","Qwen/Qwen2.5-1.5B-Instruct")
DEPS=("torch","transformers","peft","accelerate","safetensors")
KEY=secrets.token_hex(24)
LIMIT=4*1024*1024
lock=threading.RLock()
stop=threading.Event()
state={"busy":False,"stage":"就绪","history":[]}
loaded={}
progress_callback=None
def model_source(config):
    mid=config["model"]
    if mid not in MODELS:
        raise ValueError("只支持列出的两个 Qwen 底座。")
    envkey="LIANMO_MODEL_05" if mid==MODELS[0] else "LIANMO_MODEL_15"
    local=os.getenv(envkey)
    if local:
        path=Path(local).expanduser().resolve()
        if not (path/"config.json").is_file() or not list(path.glob("*.safetensors")):
            raise RuntimeError(f"{envkey} 不是完整的本地模型目录，请检查 config.json 和 safetensors 文件。")
        return str(path), {"local_files_only":True}
    if config.get("local_sha256"):
        raise RuntimeError(f"这个版本由本地底座训练。请先设置 {envkey} 指向原模型目录。")
    return mid,{"revision":config.get("revision") or "main"}


def local_sha256(folder):
    """Hash weight and tokenizer files without copying multi-GB files into RAM."""
    folder = Path(folder)
    digest = hashlib.sha256()
    for file in sorted(folder.iterdir()):
        if file.is_file() and file.suffix.lower() in {".json",".safetensors",".txt",".jinja",".model"}:
            digest.update(file.name.encode("utf-8"))
            with file.open("rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()

class Halted(Exception): pass

def write(path,data):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def send(**kw):
    with lock: state.update(kw)
    if progress_callback: progress_callback(kw)

def status():
    with lock: return deepcopy(state)

def check_stop():
    if stop.is_set(): raise Halted()

def clean(s):
    return str(s).strip().replace("<|","＜｜").replace("|>","｜＞")

def messages(role,e,with_answer=False):
    q=clean(e['q'])
    if not q: raise ValueError('用户问题不能为空')
    prev=e.get('prev',[])
    if not isinstance(prev,list) or len(prev)%2 or any(not isinstance(t,str) or not t.strip() for t in prev): raise ValueError("对话历史应按用户和助手成对排列")
    ms=[dict(role="system",content=clean(role))]
    for i,t in enumerate(prev):
        ms.append(dict(role=("user","assistant")[i%2],content=clean(t)))
    u='【可参考资料】\n'+(clean(e.get('ctx','')) or '无')+'\n【本轮问题】\n'+q
    ms.append(dict(role='user',content=u))
    if with_answer:
        if not clean(e['a']): raise ValueError('缺少理想回答')
        ms.append(dict(role='assistant',content=clean(e['a'])))
    return ms

def build_tokens(tok,role,e):
    ms=messages(role,e,True)
    before=tok.apply_chat_template(ms[:-1],tokenize=True,add_generation_prompt=True)
    full=tok.apply_chat_template(ms,tokenize=True,add_generation_prompt=False)
    if full[:len(before)]!=before or len(full)<=len(before):
        raise ValueError("聊天模板无法准确分离最后一轮回答。")
    if len(full)>768: raise ValueError(f"样本共 {len(full)} 个 token。请缩短至 768 以内，问题为 {e['q'][:26]}")
    labels=[-100]*len(before)+full[len(before):]
    return full,labels

def validate(d):
    if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("name", "role")):
        raise ValueError("缺少项目名或角色设定。")
    if not all(isinstance(d.get(k), list) and all(isinstance(e,dict) for e in d[k])
               for k in ("train","valid","tests")):
        raise ValueError("训练、验证与盲测数据必须是样本列表。")
    c=d['config']
    if c['model'] not in MODELS: raise ValueError('请选择内置 Qwen 底座')
    if c['device'] not in ('auto','cpu','cuda','mps'): raise ValueError("未知设备")
    if c['rank'] not in (4,8,16,32) or c["batch"] not in (1,2,4) or c['epochs'] not in range(1,11) or not 1e-6<=float(c['lr'])<=.005:
        raise ValueError('参数超出教学范围')
    if any(type(c[k]) is not int for k in ["batch","rank","epochs"]):
        raise ValueError("轮次、批大小和秩必须是整数。")
    if not 1<=len(d["tests"])<=30: raise ValueError("请准备 1–30 道盲测题。")
    if not 1<=len(d['train'])<=500 or not 1<=len(d['valid'])<=100: raise ValueError('请准备 1–500 条训练样本、1–100 条验证样本。')
    for e in d["tests"]:
        if not isinstance(e.get("q"),str):
            raise ValueError("请填写盲测题。")
        if not isinstance(e.get("goal"),str) or not e["goal"].strip():
            raise ValueError("请填写盲测标准。")
        messages(d["role"],e)
    seen=set()
    for e in d['train']+d['valid']+d['tests']:
        if not isinstance(e.get("q"),str) or not clean(e["q"]): raise ValueError('用户问题不能为空')
        k=re.sub(r'\W','',e['q'].lower())
        if not k or k in seen: raise ValueError('训练、验证、测试样本有重复问题。')
        seen.add(k)
    for e in d['train']+d['valid']:
        if not isinstance(e.get("a"),str) or not isinstance(e.get("ctx",""),str):
            raise ValueError("理想回答与资料必须为文本。")
        messages(d['role'],e,True)

def clear():
    loaded.clear()
    gc.collect()
    if 'torch' in sys.modules:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
        if torch.backends.mps.is_available():torch.mps.empty_cache()

def base_model(c):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from transformers import set_seed
    if c['model'] not in MODELS:raise ValueError("无效的底座")
    set_seed(42)
    dev=resolve_device(c['device'])
    source,kwargs=model_source(c)
    if kwargs.get("local_files_only"):
        send(stage="核验本地模型与分词器文件",device=dev)
        fingerprint=local_sha256(source)
        if c.get("local_sha256",fingerprint)!=fingerprint:
            raise RuntimeError("本地底座文件发生变化，请恢复训练时使用的模型目录。")
        if c.get("revision"):
            raise RuntimeError("此版本使用 Hub 底座训练。请取消 LIANMO_MODEL 设置，使用原版本缓存。")
        c["local_sha256"]=fingerprint
    dtype=torch.bfloat16 if dev=='cuda' and (torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported()) else torch.float32
    send(stage="正在载入本地底座" if kwargs.get("local_files_only") else "正在载入底座，首次需要联网下载",device=dev)
    tokenizer=AutoTokenizer.from_pretrained(source,trust_remote_code=False,**kwargs)
    check_stop()
    base=AutoModelForCausalLM.from_pretrained(source,torch_dtype=dtype,trust_remote_code=False,
        use_safetensors=True,attn_implementation="sdpa" if dev=="cuda" else "eager",
        low_cpu_mem_usage=True,**kwargs)
    n=base.num_parameters()
    lo,hi=(350_000_000,750_000_000) if c['model']==MODELS[0] else (1_100_000_000,2_000_000_000)
    if getattr(base.config,"model_type","")!="qwen2" or not lo<n<hi:
        raise ValueError("本地模型与所选 Qwen2.5 底座规格不符，请核对模型目录。")
    base=base.to(dev)
    if source==c["model"] and getattr(base.config, "_commit_hash", None):
        c["revision"]=base.config._commit_hash
    send(stage="底座就绪",architecture=base.config.model_type,base_parameters=n,dtype=str(dtype))
    check_stop()
    return tokenizer,base,dev

def collate(rows,pad):
    n=max(len(a) for a,b in rows)
    return {'input_ids':[a+[pad]*(n-len(a)) for a,b in rows],
        'labels':[b+[-100]*(n-len(b)) for a,b in rows],
        'attention_mask':[[1]*len(a)+[0]*(n-len(a)) for a,b in rows]}

def train(d):
    validate(d)
    import torch
    from peft import LoraConfig,get_peft_model
    clear()
    c=deepcopy(d['config'])
    c.pop("revision",None)
    c.pop("local_sha256",None)
    tok,base,dev=base_model(c)
    hardware=summary(dev)
    hardware.update(dtype=str(base.dtype),parameters=base.num_parameters())
    trainset=[build_tokens(tok,d['role'],e) for e in d['train']]
    validset=[build_tokens(tok,d['role'],e) for e in d['valid']]
    lcfg=LoraConfig(r=c['rank'],lora_alpha=2*c['rank'],lora_dropout=.05,
        bias='none',target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
    model=get_peft_model(base,lcfg)
    params=[p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in n for n,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("可训练权重异常")
    size=sum(p.numel() for p in params)
    initial=[p.detach().cpu().clone() for p in params]
    best_delta=0.0
    opt=torch.optim.AdamW(params,lr=float(c['lr']),weight_decay=.01)
    rng=random.Random(42)
    bs=int(c['batch'])
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    def forward(pack):
        inputs={k:torch.tensor(v,dtype=torch.long,device=dev) for k,v in collate(pack,pad).items()}
        return model(**inputs,use_cache=False).loss
    @torch.no_grad()
    def metric(rows,label):
        model.eval()
        n=0;total=0.
        for i in range(0,len(rows),bs):
            check_stop()
            send(stage=label,example=min(i+bs,len(rows)),count=len(rows))
            pack=rows[i:i+bs]
            cnt=sum(sum(y!=-100 for y in a[1:]) for _,a in pack)
            total+=forward(pack).item()*cnt
            n+=cnt
        if not math.isfinite(total) or n<1:raise ValueError('损失异常，请减小学习率或检查样本')
        return total/n
    RUNS.mkdir(exist_ok=True,parents=True)
    id='q'+time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(3)
    best=float('inf');best_epoch=0;hist=[];steps=0;loss_steps=[];max_grad=0.0
    send(trainable=size,steps=0,total=c['epochs']*math.ceil(len(trainset)/bs))
    with TemporaryDirectory(prefix='training-',dir=RUNS) as tmp:
        folder=Path(tmp)/'version'
        for epoch in range(c['epochs']+1):
            send(epoch=epoch)
            if epoch:
                model.train()
                order=list(range(len(trainset)));rng.shuffle(order)
                for i in range(0,len(order),bs):
                    check_stop()
                    pack=[trainset[k] for k in order[i:i+bs]]
                    opt.zero_grad(set_to_none=True)
                    loss=forward(pack)
                    val=loss.detach().item()
                    if not math.isfinite(val):raise ValueError("损失异常，请检查学习率。")
                    loss.backward()
                    grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    max_grad=max(max_grad,grad.item())
                    opt.step();steps+=1;loss_steps.append(val)
                    send(stage='更新 LoRA 权重',steps=steps,batchLoss=val,example=i+len(pack),count=len(order))
            tr=metric(trainset,'核对训练损失');va=metric(validset,'核对验证损失')
            hist.append(dict(epoch=epoch,train=tr,valid=va))
            if epoch>0 and va<best:
                best_delta=max((p.detach().cpu()-w).abs().max().item() for p,w in zip(params,initial))
                if not math.isfinite(best_delta) or best_delta<=0 or max_grad<=0:
                    raise RuntimeError("未检测到有效 LoRA 权重变化，请检查梯度和精度。")
                best=va;best_epoch=epoch
                model.save_pretrained(folder/'adapter',safe_serialization=True,save_embedding_layers=False)
            send(history=hist.copy(),bestEpoch=best_epoch)
        check_stop()
        data={k:deepcopy(d[k]) for k in ['config','train','valid','tests','role','name']}
        data['config']=c
        info=dict(purpose=d.get("purpose","train"),max_grad_norm=max_grad,hardware=hardware,packages=installed_versions(),seed=42,adapter_max_delta=best_delta,id=id,kind='qwen',created=int(time.time()*1000),name=d['name'],config=c,history=hist,bestEpoch=best_epoch,
            trainable=size,device=dev,steps=steps,batchLosses=loss_steps,snapshot=data,trainHash=hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest())
        write(folder/'version.json',info)
        with (folder/'loss.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['epoch','train','valid'])
            w.writeheader()
            w.writerows(hist)
        (folder/'train.jsonl').write_text(''.join(json.dumps({'messages':messages(d['role'],e,True)},ensure_ascii=False)+'\n' for e in d['train']),encoding='utf8')
        folder.rename(RUNS/id)
    return id

def version(key):
    if not re.fullmatch(r'q[0-9]{8}-[0-9]{6}-[a-f0-9]{6}',key):raise ValueError("无效版本")
    return json.loads((RUNS/key/'version.json').read_text(encoding='utf8'))

def list_versions():
    out=[]
    for f in sorted(RUNS.glob('q*/version.json'),reverse=True):
        try:out.append(version(f.parent.name))
        except (ValueError,OSError,KeyError):pass
    return sorted(out,key=lambda v:v.get("created",0),reverse=True)

def compare(d):
    import torch
    from peft import PeftModel
    v=version(d['id'])
    if loaded.get('id')!=v['id'] or (d.get('device') not in (None,'auto',loaded.get('dev'))):
        clear()
        c=deepcopy(v['config'])
        c['device']=d.get('device',preferred_device())
        tok,base,dev=base_model(c)
        model=PeftModel.from_pretrained(base,str(RUNS/v['id']/'adapter'),is_trainable=False)
        model.eval()
        loaded.update(id=v['id'],tok=tok,model=model,dev=dev)
    tok=loaded['tok'];model=loaded['model'];dev=loaded['dev']
    out=[]
    role=v['snapshot']['role']
    if not 1<=len(d['items'])<=30:raise ValueError("单次最多 30 题")
    with torch.inference_mode():
        for i,x in enumerate(d['items']):
            ms=messages(role,x)
            ids=tok.apply_chat_template(ms,tokenize=True,add_generation_prompt=True,return_tensors='pt').to(dev)
            if ids.shape[1]>3072:raise ValueError("本轮上下文超出 3072 个词元。请缩短问题或重开对话。")
            answers=[]
            for tuned in (False,True):
                check_stop()
                send(stage='微调版生成中' if tuned else '原模型生成中',example=i+1,count=len(d['items']))
                with (nullcontext() if tuned else model.disable_adapter()):
                    z=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                        max_new_tokens=max(1,min(int(d.get('max_new_tokens',176)),256)),pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id,
                        top_k=None,temperature=None,top_p=None,use_cache=True)
                    answers.append(tok.decode(z[0,ids.size(1):].tolist(),skip_special_tokens=True).strip())
            out.append(answers)
            send(answers=out.copy())
    return out

def execute(op,d):
    try:
        missing=[p for p in DEPS if importlib.util.find_spec(p) is None]
        if missing:raise RuntimeError('缺少 '+', '.join(missing)+'。请运行 LianMo.bat 菜单 1 或 python lianmo.py setup。')
        if op=='train':
            result=train(d)
            clear()
            send(stage='权重与训练参数已保存',result=result)
        else:
            out=compare(d);send(stage='生成完成',answers=out)
    except Halted:
        send(stage='任务已停止',error='已停止，未完成的训练不会保存为正式版本。')
    except Exception as e:
        send(stage='任务未完成',error=type(e).__name__+' · '+str(e)[:520])
    finally:
        gc.collect()
        send(busy=False)

def start(op,d):
    with lock:
        if state['busy']:raise ValueError("另一个任务正在执行")
        if op=='train':validate(d)
        token=secrets.token_hex(5)
        stop.clear();state.clear()
        state.update(busy=True,task=token,op=op,stage='准备运行环境',history=[])
        threading.Thread(target=execute,args=(op,d),daemon=True).start()
    return dict(task=token)

def dispatch(path,data):
    if path=='info':return dict(preferred=preferred_device(),missing=[p for p in DEPS if not importlib.util.find_spec(p)],versions=list_versions(),directory=str(RUNS),status=status())
    if path=='status':return status()
    if path in ('train','compare'):return start(path,data)
    if path=='stop':stop.set();return dict(ok=True)
    if path=='release':
        with lock:
            if state['busy']:raise ValueError("请等待任务结束")
            clear()
        return dict(ok=True)
    raise ValueError("未知操作")

class Handler(BaseHTTPRequestHandler):
    def reply(self,code,obj,kind="application/json"):
        raw=obj.encode() if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code);self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(raw)))
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Referrer-Policy","no-referrer")
        self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        if self.path!='/' or self.headers.get('Host')!=self.server.name:return self.reply(404,{})
        return self.reply(200,(ROOT/'index.html').read_text(encoding='utf8').replace('content="STUDIO_LOCAL_KEY"','content="'+KEY+'"',1),'text/html')
    def do_POST(self):
        if (self.headers.get('Host')!=self.server.name or self.headers.get('Origin')!='http://'+self.server.name or
            self.headers.get('X-Lianmo')!=KEY or not self.path.startswith('/api/')):
            return self.reply(403,dict(error='本地会话已变化，请刷新页面'))
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=LIMIT:raise ValueError("请求太大")
            self.reply(200,dispatch(self.path[5:],json.loads(self.rfile.read(n))))
        except Exception as e:self.reply(400,dict(error=str(e)[:500]))
    def log_message(self,*args):pass

def main(port=18463,open_tab=True):
    for port in (port,0):
        try:srv=ThreadingHTTPServer(('127.0.0.1',port),Handler);break
        except OSError:
            if port==0:raise
    srv.name=f"127.0.0.1:{srv.server_port}"
    url='http://'+srv.name+'/'
    print("练模 2.1 · 请保留此窗口。退出请按 Ctrl+C。\n"+url,flush=True)
    if open_tab: webbrowser.open(url)
    try:srv.serve_forever()
    except KeyboardInterrupt:stop.set()
    finally:srv.server_close()
if __name__=='__main__':main()
