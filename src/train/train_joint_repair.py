"""在已融合的 Qwen3.5-2B 上做短程「GRPO 检索词自蒸馏 + Listwise 重排」混合微调，
修复单模型融合后的检索词重复/格式退化，并保持重排准确率，最后重新合并为单个标准模型目录。

    python src/train/train_joint_repair.py --steps 80
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import argparse
import math
import random
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

import core as c
import listwise90 as lw
import listwise_fast as lwf
import train_sft as sft


MERGED = c.ROOT / "models/qwen3.5-2b-hazard"
BASE = c.STUDENT_MODEL
EXTRA_FILES = ("chat_template.jinja", "video_preprocessor_config.json", "configuration.json")
OUT = c.RUNS / "joint_repair"
SEED = 2026


def enable_fla(model):
    fn = lwf.kernel()
    layers = [m for m in model.modules() if callable(getattr(m, "chunk_gated_delta_rule", None))]
    if not layers:
        raise RuntimeError("找不到线性注意力层")
    for layer in layers:
        layer.chunk_gated_delta_rule = fn
    print(f"FLA 已启用 {len(layers)} 层", flush=True)


def load_training_data(docs):
    train_labels = c.load_labels(c.TRAIN_LABELS, docs)
    val_labels = c.load_labels(lw.VAL, docs)
    pool = c.read_jsonl(lw.OUT / "pool.jsonl")
    if [r["image_name"] for r in pool[:len(train_labels)]] != [r["image_name"] for r in train_labels]:
        raise RuntimeError("pool.jsonl 训练集顺序不匹配")
    if [r["image_name"] for r in pool[len(train_labels):]] != [r["image_name"] for r in val_labels]:
        raise RuntimeError("pool.jsonl 验证集顺序不匹配")

    qdir = lw.OUT / "queries"
    query_rows = []
    for r in train_labels:
        q = c.read_json(qdir / (r["image_name"] + ".json")).get("queries")
        if c.strict_queries(c.answer_text(q)) == q:
            query_rows.append(dict(image_name=r["image_name"], hazard_name=r["hazard_name"], queries=q))

    rerank_train = pool[:len(train_labels)]
    rerank_val = pool[len(train_labels):]
    print(f"训练数据：GRPO 检索词 {len(query_rows)} 条，Listwise 重排 {len(rerank_train)} 条；验证集 {len(rerank_val)} 条",
          flush=True)
    return query_rows, rerank_train, val_labels, rerank_val


def query_loss(processor, model, row):
    features = sft.encode(processor, row)
    batch = {k: (v.to("cuda") if isinstance(v, torch.Tensor) else v) for k, v in features.items()}
    loss = model(**batch, use_cache=False).loss
    if not torch.isfinite(loss):
        raise RuntimeError("查询任务 loss 异常：" + row["image_name"])
    return loss


def rerank_loss(processor, model, letters, row, docs, epoch):
    ids, _ = lw.choices(row, docs, True, epoch)
    values = lw.logits(processor, model, letters, row, ids, docs)
    same = [k != row["gold"] and docs[k].strip() == docs[row["gold"]].strip() for k in ids]
    if any(same):
        values = values.masked_fill(torch.tensor(same, device=values.device), -torch.inf)
    loss = -values.log_softmax(0)[ids.index(row["gold"])]
    if not torch.isfinite(loss):
        raise RuntimeError("重排任务 loss 异常：" + row["image_name"])
    return loss


@torch.inference_mode()
def eval_validation(processor, model, letters, val_labels, rerank_val, docs):
    model.eval()
    t1 = t3 = t5 = full = 0
    for row in rerank_val:
        ids, pool = lw.choices(row, docs, False, 0)
        full += row["gold"] in pool
        values = lw.logits(processor, model, letters, row, ids, docs)
        order = values.argsort(descending=True).tolist()
        ranked = [ids[j] for j in order]
        t1 += row["gold"] == ranked[0]
        t3 += row["gold"] in ranked[:3]
        t5 += row["gold"] in ranked[:5]

    valid_q = 0
    for row in val_labels:
        q = c.student_generate(processor, model, c.student_inputs(processor, row))
        if q:
            valid_q += 1

    return dict(total=len(val_labels), valid_queries=valid_q, full=full, top1=t1, top3=t3, top5=t5)


def save_merged_model(model, processor, dest):
    dest = Path(dest)
    staging = dest.with_name(dest.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    if type(merged) is not Qwen3_5ForConditionalGeneration:
        raise RuntimeError(f"合并后类型异常：{type(merged)}")
    merged.eval()
    merged.save_pretrained(staging, safe_serialization=True, max_shard_size="10GB")
    processor.save_pretrained(staging)
    for name in EXTRA_FILES:
        src = BASE / name
        dst = staging / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
    if dest.exists():
        shutil.rmtree(dest)
    staging.replace(dest)
    total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"已导出修复后的标准单模型：{dest}（{total / 2**30:.2f} GiB）", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--acc", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--query-weight", type=float, default=1.0)
    parser.add_argument("--rerank-weight", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=MERGED)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    docs = c.load_docs()
    query_rows, rerank_train, val_labels, rerank_val = load_training_data(docs)

    torch.manual_seed(SEED)
    rng_q = random.Random(SEED + 1)
    rng_r = random.Random(SEED + 2)
    q_order = query_rows.copy()
    r_order = rerank_train.copy()
    rng_q.shuffle(q_order)
    rng_r.shuffle(r_order)

    processor = AutoProcessor.from_pretrained(MERGED, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 1280**2}
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        MERGED, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to("cuda")
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=c.LORA_TARGETS, bias="none"))
    enable_fla(model)
    model.get_base_model().model.visual.eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = [p for p in model.parameters() if p.requires_grad]
    print("可训练 LoRA 参数量", sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    tok = processor.tokenizer
    letters = torch.tensor([tok.encode(ch, add_special_tokens=False)[0] for ch in lw.LETTERS], device="cuda")

    warmup = min(10, max(1, args.steps // 8))
    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    t0 = time.monotonic()
    q_idx = r_idx = 0
    for step in range(1, args.steps + 1):
        model.train()
        model.get_base_model().model.visual.eval()
        scale = lr_scale(step - 1)
        for group in opt.param_groups:
            group["lr"] = args.lr * scale
        opt.zero_grad(set_to_none=True)

        q_sum = r_sum = 0.0
        for _ in range(args.acc):
            qr = q_order[q_idx % len(q_order)]
            rr = r_order[r_idx % len(r_order)]
            q_idx += 1
            r_idx += 1

            ql = query_loss(processor, model, qr)
            (ql * (args.query_weight / args.acc)).backward()
            q_sum += ql.item() / args.acc

            rl = rerank_loss(processor, model, letters, rr, docs, epoch=10 + (r_idx // len(r_order)))
            (rl * (args.rerank_weight / args.acc)).backward()
            r_sum += rl.item() / args.acc

        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        opt.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed = time.monotonic() - t0
            print(f"step {step:>3}/{args.steps}  q_loss={q_sum:.4f}  r_loss={r_sum:.4f}  "
                  f"grad={grad:.3f}  lr={opt.param_groups[0]['lr']:.2e}  用时={elapsed:.1f}s  "
                  f"显存峰值={torch.cuda.max_memory_reserved()/2**20:.0f}MiB", flush=True)
        if step == args.steps // 2:
            model.save_pretrained(OUT / f"step-{step}", save_embedding_layers=False)

    model.save_pretrained(OUT / "final", save_embedding_layers=False)
    print("正在 100 张验证集上评估修复效果（重排 + 查询有效率）", flush=True)
    metrics = eval_validation(processor, model, letters, val_labels, rerank_val, docs)
    c.save_json(OUT / "val_metrics.json", metrics)
    print("验证集结果：", metrics, flush=True)

    # Restore original SDPA before exporting clean weights
    save_merged_model(model, processor, args.output)


if __name__ == "__main__":
    main()
