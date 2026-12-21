"""检索 LoRA：让 Qwen3-VL-Embedding-2B 编码的教师检索词更接近标注法规。

法规向量直接取现有 FAISS 索引、不参与训练，所以训练后不必重建索引。每张图 3 条检索词，
损失取“三条里至少一条排到标注法规”的概率；同一原文的重复切片不算负例。

    python src/train/train_embed.py
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import argparse
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from core import (RUNS, Encoder, check, doc_bank, guard, load_docs, load_index, read_jsonl,
                    save_json, wait_gpu)

TEACHER = RUNS / "teacher_queries90/train.jsonl"
TEMPERATURE = 0.03
BATCH = 16
TARGETS = r"^language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"


def bag_loss(scores, gold):
    """P(三条至少一条命中) = p1 + (1-p1)p2 + (1-p1)(1-p2)p3，在对数空间计算。"""
    import torch
    import torch.nn.functional as F
    scores = scores.reshape(len(gold), 3, -1)
    column = gold[:, None, None].expand(-1, 3, 1)
    total = scores.logsumexp(-1)
    hit = scores.gather(-1, column).squeeze(-1) - total
    miss = scores.scatter(-1, column, -torch.inf).logsumexp(-1) - total
    before = F.pad(miss[:, :2].cumsum(-1), (1, 0))
    return -torch.logsumexp(hit + before, dim=1).mean()


def training_rows(docs):
    position = {k: i for i, k in enumerate(docs)}
    same_text = defaultdict(list)
    for i, text in enumerate(docs.values()):
        same_text[text.strip()].append(i)
    rows = []
    for r in read_jsonl(TEACHER):
        p = position[int(r["clause_id"])]
        check(len(r["queries"]) == 3, "检索词数量错误：" + r["image_name"])
        rows.append(dict(queries=r["queries"], pos=p,
                         ignore=[j for j in same_text[docs[r["clause_id"]].strip()] if j != p]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "embed_queries")
    parser.add_argument("--init", type=Path, help="从已有检索 LoRA 继续训练；不填则新建 LoRA")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--micro", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--limit", type=int, help="只取前 N 张，用于试跑")
    args = parser.parse_args()
    import torch
    from peft import LoraConfig, get_peft_model

    docs = load_docs()
    rows = training_rows(docs)
    rows = rows[:args.limit] if args.limit else rows
    print(f"训练 {len(rows)} 张，每张 3 条检索词", flush=True)
    index = load_index(docs)
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", dict(rows=len(rows), init=str(args.init), epochs=args.epochs, lr=args.lr,
                                                batch=BATCH, micro=args.micro, temperature=TEMPERATURE))

    wait_gpu()
    torch.manual_seed(42)
    encoder = Encoder(args.init, trainable=True)
    if not args.init:
        encoder.model = get_peft_model(encoder.model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                                 target_modules=TARGETS))
    model = encoder.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    check(params and all("lora_" in k and "language_model" in k for k, p in model.named_parameters()
                         if p.requires_grad), "只允许训练语言层 LoRA")
    model.print_trainable_parameters()
    bank = torch.from_numpy(doc_bank(index)).to("cuda")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(rows) / BATCH)
    total = args.epochs * steps
    warm = max(1, round(0.05 * total))

    def objective(part):
        scores = encoder.vectors([q for r in part for q in r["queries"]]) @ bank.T / TEMPERATURE
        for j, r in enumerate(part):
            if r["ignore"]:
                scores[3 * j:3 * j + 3, r["ignore"]] = -torch.inf
        return bag_loss(scores, torch.tensor([r["pos"] for r in part], device="cuda"))

    for epoch in range(1, args.epochs + 1):
        order = random.Random(42 + epoch).sample(rows, len(rows))
        model.train()
        model.get_base_model().visual.eval()
        started, loss_sum = time.monotonic(), 0.0
        for i in range(steps):
            if i % 5 == 0:
                guard()
            step = (epoch - 1) * steps + i + 1
            ratio = step / warm if step <= warm else 0.5 + 0.5 * math.cos(math.pi * (step - warm) / max(1, total - warm))
            optimizer.param_groups[0]["lr"] = args.lr * ratio
            optimizer.zero_grad(set_to_none=True)
            batch = order[i * BATCH:(i + 1) * BATCH]
            current = 0.0
            for start in range(0, len(batch), args.micro):
                part = batch[start:start + args.micro]
                loss = objective(part) * (len(part) / len(batch))
                loss.backward()
                current += loss.item()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            check(math.isfinite(current), "训练损失异常")
            optimizer.step()
            loss_sum += current * len(batch)
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == steps:
                print(f"第 {epoch}/{args.epochs} 轮 {i + 1}/{steps} loss={current:.4f} grad={grad:.3f} "
                      f"耗时 {time.monotonic() - started:.0f}s", flush=True)
        dest = args.output / f"epoch-{epoch}"
        model.save_pretrained(dest, save_embedding_layers=False)
        save_json(dest / "metrics.json", dict(epoch=epoch, loss=loss_sum / len(rows)))
    print("峰值显存 MiB", round(torch.cuda.max_memory_reserved() / 2**20))
    print("完成，测试时用 --embedder", args.output / f"epoch-{args.epochs}", flush=True)


if __name__ == "__main__":
    main()
