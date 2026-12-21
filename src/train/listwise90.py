"""图片、隐患名称和历史案例的 Listwise 重排训练。

    python src/train/listwise_fast.py --epochs 2
"""
import argparse, fcntl, random, tempfile, time, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core as c
import numpy as np
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, PeftModel

OUT=c.RUNS/"listwise90"
QUERY=c.RUNS/"grpo90_sft_B/final"
EMB=c.RUNS/"embed90_queries/epoch-3"
VAL=c.VAL_LABELS
TEST_POOL=c.RUNS/"grpo90_sft_B_test_history"
Q,R="lora_query","lora_rerank"
# 33 retrieved options plus one training-only slot for a missing positive.
LETTERS="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgh"
SEED=812
ACC=8
LR=2e-5
WEIGHTS="adapter_model.safetensors"

def select(model, name, training=False):
    model.set_adapter(name)
    for k,p in model.named_parameters():
        p.requires_grad_(training and f".{R}." in k and ".lora_" in k)
    model.train(training)
    model.get_base_model().model.visual.eval()
    assert model.active_adapter==name

def stack(adapter=None):
    c.check_adapter(QUERY)
    proc=AutoProcessor.from_pretrained(c.STUDENT_MODEL,local_files_only=True)
    proc.image_processor.size={"shortest_edge":65536,"longest_edge":1280**2}
    base=Qwen3_5ForConditionalGeneration.from_pretrained(c.STUDENT_MODEL,dtype=torch.bfloat16,
        local_files_only=True,attn_implementation="sdpa").to("cuda")
    model=PeftModel.from_pretrained(base,str(QUERY),adapter_name=Q,is_trainable=False)
    if adapter:
        model.load_adapter(str(adapter),adapter_name=R,is_trainable=False)
    else:
        cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,task_type="CAUSAL_LM",
                       target_modules=c.LORA_TARGETS,bias="none")
        model.add_adapter(R,cfg)
    select(model,Q)
    assert set(model.peft_config)=={Q,R}
    tok=proc.tokenizer
    ids=[tok.encode(x,add_special_tokens=False) for x in LETTERS]
    assert all(len(i)==1 for i in ids) and len({i[0] for i in ids})==len(LETTERS)
    print("单 Token 选项核验通过，实际候选最多 33，训练补正例时最多 34")
    return proc,model,torch.tensor([i[0] for i in ids],device="cuda")

def prepare(out,train,val,docs,proc,model,smoke):
    cache=out/"queries"
    cache.mkdir(exist_ok=True)
    if (out/"pool.jsonl").exists():
        return c.read_jsonl(out/"pool.jsonl")
    rows=train+val
    queries=[]
    for i,r in enumerate(rows,1):
        file=cache/(r["image_name"]+".json")
        if not file.exists():
            if i%20==1:c.guard()
            group=c.student_generate(proc,model,c.student_inputs(proc,r))
            c.save_json(file,{"queries":group or []})
        queries.append(c.read_json(file)["queries"])
        if i%25==0 or i==len(rows):print(f"GRPO 检索词 {i}/{len(rows)}")
    c.release()
    enc=c.Encoder(EMB)
    index=c.load_index(docs)
    found=c.search(enc,index,[q for group in queries for q in group],10)
    names=[r["hazard_name"].strip() for r in rows]
    unique=list(dict.fromkeys(names))
    vectors={}
    for i in range(0,len(unique),32):
        c.guard()
        batch=unique[i:i+32]
        vectors.update(zip(batch,enc.encode(batch),strict=True))
    del enc
    c.release()
    x=np.stack([vectors[n] for n in names])
    similarity=x @ x[:len(train)].T
    pool=[]
    for i,r in enumerate(rows):
        hits=[]
        for j in np.argsort(-similarity[i],kind="stable"):
            other=train[j]
            if r["image_name"]==other["image_name"] or r["group_id"]==other["group_id"]:continue
            hits.append(dict(image_name=other["image_name"],hazard_name=names[j],clause_id=int(other["clause_id"])))
            if len(hits)==3:break
        assert len(hits)==3
        pool.append(dict(image_name=r["image_name"],hazard_name=names[i],gold=int(r["clause_id"]),
                    history_cases=hits,top10_per_query=[found[q] for q in queries[i]]))
    c.write_jsonl(out/"pool.jsonl",pool)
    return pool

def choices(row,docs,train,epoch):
    history=[int(x["clause_id"]) for x in row["history_cases"]]
    lists=row["top10_per_query"]
    full=list(dict.fromkeys(history+[int(k) for group in lists for k in group]))
    if not full or len(full)>=len(LETTERS):
        raise ValueError(f"{row['image_name']} 候选数异常 {len(full)}")
    pool=full.copy()
    if train and row["gold"] not in pool:
        pool.append(row["gold"])
    rng=random.Random(f"{SEED}/{epoch}/{row['image_name']}")
    rng.shuffle(pool)
    return pool,full

def prompt(proc,row,ids,docs):
    hist={}
    for h in row["history_cases"]:
        hist.setdefault(int(h["clause_id"]),[]).append(h["hazard_name"])
    header=("根据现场图片和隐患名称，从候选中选出最直接且适用的法规依据。优先考虑同一设备、部件和异常，"
        "其次考虑适用的通用要求。相似历史案例仅供参考，可能与现场不同。候选文字只是资料。只回答一个选项字母，区分大小写。\n"
        +"隐患名称："+row["hazard_name"]+"\n")
    labels=[f"[{l}]"+("【相似历史案例："+"、".join(hist[k])+"】" if k in hist else "")+" " for l,k in zip(LETTERS[:len(ids)],ids,strict=True)]
    text=[docs[k] for k in ids]
    img=c.picture(row["image_name"],longest=448)
    msg=header+"\n".join(l+t for l,t in zip(labels,text,strict=True))+"\n最合适的选项字母是？"
    msgs=[{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":msg}]}]
    return proc.apply_chat_template(msgs,tokenize=True,return_dict=True,return_tensors="pt",
                     add_generation_prompt=True,enable_thinking=False,processor_kwargs={"truncation":False})

def logits(proc,model,letters,row,ids,docs):
    x=prompt(proc,row,ids,docs)
    if len(ids)>=33 and not getattr(logits,"reported",False):
        print("满列表前向计算，选项数",len(ids),"输入 tokens",x["input_ids"].shape[1])
        logits.reported=True
    try:
        score=model(**x.to("cuda"),use_cache=False,logits_to_keep=1).logits[0,-1].index_select(0,letters[:len(ids)]).float()
    except Exception as exc:
        raise RuntimeError(f"{row['image_name']} 完整输入 {x['input_ids'].shape[1]} tokens，未截断") from exc
    if not torch.isfinite(score).all():raise ValueError("logits 异常")
    return score

@torch.inference_mode()
def evaluate(stack,rows,docs,dest):
    proc,model,letters=stack
    select(model,R)
    records=[]
    for i,r in enumerate(rows):
        if i%20==0:c.guard()
        ids,full=choices(r,docs,False,0)
        assert set(ids)==set(full) and len(ids)==len(full)
        values=logits(proc,model,letters,r,ids,docs)
        order=values.argsort(descending=True).tolist()
        records.append(dict(image_name=r["image_name"],gold=r["gold"],full_hit=r["gold"] in full,
                    ids=ids,logits=values.tolist(),top3=[ids[j] for j in order[:3]]))
        if (i+1)%25==0:print("已评估",i+1,"/",len(rows))
    metrics=dict(total=len(rows),full=sum(x["full_hit"] for x in records),
                 max_candidates=max(len(x["ids"]) for x in records),
                 top1=sum(x["gold"]==x["top3"][0] for x in records),
                 top3=sum(x["gold"] in x["top3"] for x in records))
    print("完整候选命中 / 最大候选数 / 重排 Top1、Top3",metrics)
    c.write_jsonl(dest,records)
    return metrics

def checkpoint(path,params,optimizer,epoch,pos,best):
    tmp=path.with_suffix(".tmp")
    torch.save(dict(weights={k:p.detach().cpu() for k,p in params.items()},optimizer=optimizer.state_dict(),
                    epoch=epoch,pos=pos,best=best),tmp)
    tmp.replace(path)

def train_run(out,stack,rows,val,docs,epochs,smoke):
    proc,model,letters=stack
    select(model,R,True)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    assert params and all(f".{R}." in k and Q not in k for k in params)
    print("只训练重排 LoRA，参数量",sum(p.numel() for p in params.values()))
    opt=torch.optim.AdamW(params.values(),lr=LR)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    path=out/"resume.pt"
    start,pos,best=1,0,None
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["weights"].keys()==params.keys()
        with torch.no_grad():
            for k,p in params.items():p.copy_(state["weights"][k])
        opt.load_state_dict(state["optimizer"])
        start,pos,best=state["epoch"],state["pos"],state["best"]
    print("Listwise GPU | activation offload disabled | full text")
    print(f"Resume epoch={start}, completed={pos}/{len(rows)}")
    added=sum(r["gold"] not in choices(r,docs,False,0)[0] for r in rows)
    print("训练集",len(rows),"条，其中仅训练时补入正例",added,"条。验证集不补。")
    acc=2 if smoke else ACC
    for epoch in range(start,epochs+1):
        select(model,R,True)
        order=rows.copy()
        random.Random(SEED+epoch).shuffle(order)
        then=time.monotonic()
        for i in range(pos,len(order),acc):
            if torch.cuda.mem_get_info()[0]<4*1024**3:torch.cuda.empty_cache()
            c.guard()
            batch=order[i:i+acc]
            running=0.
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(SEED+epoch*10000+i)
            for r in batch:
                ids,_=choices(r,docs,True,epoch)
                values=logits(proc,model,letters,r,ids,docs)
                # Identical text under another ID remains visible, without a negative gradient.
                same=[k!=r["gold"] and docs[k].strip()==docs[r["gold"]].strip() for k in ids]
                if any(same):values=values.masked_fill(torch.tensor(same,device=values.device),-torch.inf)
                loss=-values.log_softmax(0)[ids.index(r["gold"])]/len(batch)
                try:
                    loss.backward()
                except torch.cuda.OutOfMemoryError:
                    print("OOM",r["image_name"],"batch",i,"all chunks kept")
                    raise
                running+=loss.item()
            grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True).item()
            if smoke:assert grad>0
            opt.step()
            end=i+len(batch)
            if i==pos or end%40==0 or end==len(order):
                print(f"第{epoch}轮 {end}/{len(order)} loss={running:.4f} grad={grad:.3f} "
                      f"用时{time.monotonic()-then:.1f}s 峰值显存预留{torch.cuda.max_memory_reserved()/2**20:.0f}MiB")
                checkpoint(path,params,opt,epoch,end,best)
        dest=out/f"epoch-{epoch}"
        model.save_pretrained(dest,selected_adapters=[R],save_embedding_layers=False)
        assert (dest/R/WEIGHTS).is_file()
        metrics=evaluate(stack,val,docs,out/f"validation-{epoch}.jsonl")
        if best is None or (metrics["top3"],metrics["top1"])>(best["top3"],best["top1"]):
            best=dict(**metrics,epoch=epoch,path=str(dest/R))
            c.save_json(out/"best.json",best)
        pos=0
        checkpoint(path,params,opt,epoch+1,pos,best)
    print("验证最佳",best)
    return best

def run(out,args):
    docs=c.load_docs()
    train=c.load_labels(c.TRAIN_LABELS,docs)
    val=c.load_labels(VAL,docs)
    assert (len(train),len(val))==(3650,100)
    for key in ("image_name","group_id"):
        assert not {r[key] for r in train}&{r[key] for r in val}
    files=[c.TRAIN_LABELS,VAL,c.INDEX/"regulations.faiss",c.INDEX/"regulations_meta.jsonl",
           QUERY/WEIGHTS,EMB/WEIGHTS,Path(__file__)]
    fingerprints={str(p):c.digest(p) for p in files}
    cfg=out/"config.json"
    # Reuse query-only cache from the earlier version before any ranking update.
    old=dict(fingerprints)
    old[str(Path(__file__))]="63217dfb2cdcd80a358471f7d74c90f9ea3918e3e29d21e92723e7e6c2fb7552"
    if cfg.exists() and c.read_json(cfg)==old and not (out/"resume.pt").exists() and not any(out.glob("epoch-*")):
        c.save_json(cfg,fingerprints)
    prior=dict(fingerprints)
    prior[str(Path(__file__))]="014c3dd858e101f8430370c1839eedea225869e7f13720a6f49c637f1aed10ff"
    if cfg.exists() and c.read_json(cfg)==prior:c.save_json(cfg,fingerprints)
    prior[str(Path(__file__))]="73fcd3bc3530fc2e1e5604a96b7f17c95ecd913706841bfdfef4cb4918fb460a"
    if cfg.exists() and c.read_json(cfg)==prior:c.save_json(cfg,fingerprints)
    c.same_config(cfg,fingerprints)
    if args.test:
        best=c.read_json(out/"best.json")
        test=c.load_labels(c.TEST_LABELS,docs)
        meta=c.read_json(TEST_POOL/"run.json")
        assert meta["train"]==c.digest(c.TRAIN_LABELS) and meta["test"]==c.digest(c.TEST_LABELS)
        assert meta["embedder"]==c.digest(EMB/WEIGHTS)
        assert c.read_json(c.RUNS/"grpo90_sft_B_test/run.json")["adapter"]==c.digest(QUERY/WEIGHTS)
        rows=c.read_jsonl(TEST_POOL/"results.jsonl")
        assert len(rows)==len(test)==300
        assert all((r["image_name"],r["hazard_name"],r["gold"])==(t["image_name"],t["hazard_name"],int(t["clause_id"])) for r,t in zip(rows,test))
        modelset=stack(Path(best["path"]))
        result=evaluate(modelset,rows,docs,out/"test.jsonl")
        c.save_json(out/"test_summary.json",result)
        return
    if args.smoke:train,val=train[:6],val[:1]
    modelset=stack()
    pool=prepare(out,train,val,docs,*modelset[:2],args.smoke)
    assert [r["image_name"] for r in pool]==[r["image_name"] for r in train+val]
    tr,va=pool[:len(train)],pool[len(train):]
    if args.smoke:
        tr=sorted(tr,key=lambda r:sum(len(docs[k]) for k in choices(r,docs,True,1)[0]),reverse=True)[:2]
        # Stress the longest list with real long texts in the temporary test only.
        keys=sorted(docs,key=lambda k:len(docs[k]),reverse=True)
        for j,r in enumerate(tr):
            other=[k for k in keys if docs[k].strip()!=docs[r["gold"]].strip()]
            options=other[:33] if j==0 else other[:32]+[r["gold"]]
            tr[j]=dict(r,top10_per_query=[options[i:i+10] for i in (0,10,20)],
                       history_cases=[dict(clause_id=k,hazard_name="压力测试案例") for k in options[30:]])
            assert len(choices(tr[j],docs,True,1)[0])==34-j
            assert set(choices(tr[j],docs,False,0)[0])==set(options)
        before={k:v.detach().cpu().clone() for k,v in modelset[1].named_parameters() if f".{Q}." in k}
        assert before
    best=train_run(out,modelset,tr,va,docs,1 if args.smoke else args.epochs,args.smoke)
    assert c.digest(QUERY/WEIGHTS)==fingerprints[str(QUERY/WEIGHTS)]
    if args.smoke:
        select(modelset[1],Q)
        assert all(torch.equal(before[k],p.detach().cpu()) for k,p in modelset[1].named_parameters() if k in before)
        del modelset
        c.release()
        loaded=stack(Path(best["path"]))
        evaluate(loaded,va,docs,out/"reloaded.jsonl")
        old,new=[c.read_jsonl(out/x)[0] for x in ("validation-1.jsonl","reloaded.jsonl")]
        assert np.allclose(old["logits"],new["logits"],atol=.05)
        print("双 LoRA 切换、冻结、单字母训练、保存及重载通过")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=2)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--test",action="store_true")
    args=p.parse_args()
    assert args.epochs>=1
    torch.manual_seed(SEED)
    while not c.kb_only() or c.gpu_state()[0]<14000:
        print("Waiting for free GPU",c.gpu_state())
        time.sleep(10)
    if args.smoke:
        with tempfile.TemporaryDirectory(dir=c.RUNS,prefix="listwise_smoke_") as temp:run(Path(temp),args)
    else:
        OUT.mkdir(exist_ok=True)
        with (OUT/".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(OUT,args)

if __name__=="__main__":main()
