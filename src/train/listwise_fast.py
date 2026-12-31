"""用 FLA 线性注意力内核跑 Listwise 训练，数据和断点仍写在 runs/listwise90。

    python src/train/listwise_fast.py --epochs 2
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import listwise90 as base
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

torch=base.torch
original_stack=base.stack
original_logits=base.logits


def kernel():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError as exc:
        raise RuntimeError("Listwise 训练需要 flash-linear-attention，请先 pip install flash-linear-attention einops") from exc
    return chunk_gated_delta_rule


def probe(fn):
    print("FLA 首次编译和前向、反向检查中，尚未更新权重。",flush=True)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(812)
        args=dict(device="cuda",dtype=torch.bfloat16)
        shape=(1,257,16,128)
        data=[torch.randn(shape,**args) for _ in range(3)]
        data.extend([-torch.rand(shape[:-1],device="cuda"),torch.rand(shape[:-1],**args)])
        direction=torch.randn(shape,**args)

        def run(op):
            q,k,v,g,b=[t.detach().requires_grad_(True) for t in data]
            y,_=op(q,k,v,g=g,beta=b,initial_state=None,output_final_state=False,
                   use_qk_l2norm_in_kernel=True,cu_seqlens=None)
            grads=torch.autograd.grad(y,(q,k,v,g,b),grad_outputs=direction)
            return [y.detach(),*grads]

        ref=run(qwen.torch_chunk_gated_delta_rule)
        out=run(fn)
        errors=[float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-8))
                for a,b in zip(ref,out,strict=True)]
        print("FLA 输出及各梯度相对误差",[round(x,5) for x in errors],flush=True)
        if not all(x<0.05 for x in errors):
            raise RuntimeError("FLA 数值核对未通过，未更新权重，请使用原命令。")


def stack(adapter=None):
    fn=kernel()
    probe(fn)
    base.c.release()
    proc,model,letters=original_stack(adapter)
    layers=[m for m in model.modules() if callable(getattr(m,"chunk_gated_delta_rule",None))]
    if not layers:
        raise RuntimeError("找不到线性注意力层")
    for layer in layers:
        layer.chunk_gated_delta_rule=fn
    print(f"FLA 已启用 {len(layers)} 层。卷积和归一化沿用原实现。",flush=True)
    return proc,model,letters


def timed_logits(*args,**kwargs):
    if torch.is_grad_enabled():
        n=getattr(timed_logits,"n",0)
        if n%8==0:
            now=time.monotonic()
            if n:
                print(f"本次已训练 {n} 张，最近 8 张平均 {(now-timed_logits.start)/8:.2f} 秒/张",flush=True)
            timed_logits.start=now
        timed_logits.n=n+1
    else:
        timed_logits.n=0
    return original_logits(*args,**kwargs)


if __name__=="__main__":
    base.stack=stack
    base.logits=timed_logits
    base.main()
