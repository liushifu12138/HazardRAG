"""GRPO：在 SFT 学生模型上继续训练，奖励来自检索结果。

每张图采样 8 套检索词，按检索 LoRA 召回名次和 BGE 重排名次打分：
  0.5 × 召回分（最好名次 ≤1/3/10/20/50 → 1/.9/.7/.3/.1）
+ 0.4 × 重排分（BGE 把标注条款排在 ≤3/5/10 → 1/.4/.2）
+ 0.1 × 有效检索词条数 / 3
组内奖励标准化后做一次同策略更新（beta=0），每 8 张图更新一次。中断后重跑同一命令从 resume.pt 续跑。

    python src/train/train_grpo.py
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import argparse
import fcntl
import json
import random
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from core import (BGE_LORA, RUNS, TRAIN_LABELS, Encoder, bge_scores, check, digest, guard, load_bge_ranker, load_docs, load_index,
                    load_labels, load_student, read_json, release, save_json, save_student, strip_fence,
                    student_inputs, wait_gpu)

SEED = 42
SAMPLES = 8
TEMPERATURE = 0.85
LR = 1e-6
ORIGINAL_SFT = RUNS / "sft_B_teacher90_20261214_194011/final"
ORIGINAL_EMBEDDER = RUNS / "embed90_queries_teacher_20261215/epoch-3"
ORIGINAL_RANKER = BGE_LORA


def parse(raw):
    """和测试时不同：重复的检索词去重后保留，奖励里的条数项会因此变低。"""
    try:
        value = json.loads(strip_fence(raw))
    except ValueError:
        return []
    if not isinstance(value, dict) or set(value) != {"queries"}:
        return []
    queries = value["queries"]
    if not isinstance(queries, list) or len(queries) != 3 or \
            any(not isinstance(q, str) or not q.strip() or len(q) > 120 or "\n" in q for q in queries):
        return []
    return list(dict.fromkeys(" ".join(q.split()) for q in queries))


@contextmanager
def on_gpu(model):
    import torch
    release()
    guard()
    model.to("cuda").eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        model.cpu()
        release()


def rollout(model, processor, row, offset):
    import torch
    features = student_inputs(processor, row)
    end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    result = []
    with torch.inference_mode():
        for i in range(0, SAMPLES, 4):
            torch.manual_seed(SEED + offset * SAMPLES + i)
            output = model.generate(**features, max_new_tokens=256, num_return_sequences=4, num_beams=1,
                                    do_sample=True, temperature=TEMPERATURE, top_k=0, top_p=1.0,
                                    repetition_penalty=1.0, min_p=None, typical_p=1.0, eos_token_id=end,
                                    use_cache=True)
            for tokens in output[:, features["input_ids"].shape[1]:].tolist():
                if end in tokens:
                    tokens = tokens[:tokens.index(end) + 1]
                raw = processor.tokenizer.decode(tokens, skip_special_tokens=True)
                result.append(dict(tokens=tokens, queries=parse(raw) if tokens[-1] == end else []))
    return features, result


def credit(rank, table):
    if rank is not None:
        for limit, weight in table:
            if rank <= limit:
                return weight
    return 0.0


def reward(batch, variants, encoder, index, tokenizer, ranker, docs):
    import numpy as np
    texts = list(dict.fromkeys(q for group in variants for s in group for q in s["queries"]))
    found = {}
    if texts:
        with on_gpu(encoder.model):
            for start in range(0, len(texts), 32):
                part = texts[start:start + 32]
                vectors = np.ascontiguousarray(encoder.encode(part), dtype=np.float32)
                found.update(zip(part, index.search(vectors, 50)[1].tolist(), strict=True))
    for row, group in zip(batch, variants, strict=True):
        for s in group:
            lists = [found[q] for q in s["queries"]]
            ranks = [seq.index(row["clause_id"]) + 1 for seq in lists if row["clause_id"] in seq]
            s["rank"] = min(ranks, default=None)
            s["pool"] = list(dict.fromkeys(k for seq in lists for k in seq[:10]))
    pairs = list(dict.fromkeys((row["hazard_name"], docs[k]) for row, group in zip(batch, variants)
                               for s in group for k in s["pool"]))
    with on_gpu(ranker):
        scores = bge_scores(pairs, tokenizer, ranker) if pairs else {}
    for row, group in zip(batch, variants, strict=True):
        for s in group:
            order = sorted(s["pool"], key=lambda k: scores[(row["hazard_name"], docs[k])], reverse=True)
            s["bge_rank"] = order.index(row["clause_id"]) + 1 if row["clause_id"] in order else None
            s["reward"] = round(.5 * credit(s["rank"], [(1, 1.), (3, .9), (10, .7), (20, .3), (50, .1)])
                                + .4 * credit(s["bge_rank"], [(3, 1.), (5, .4), (10, .2)])
                                + .1 * len(s["queries"]) / 3, 6)


def token_logps(model, features, tokens):
    import torch
    completion = torch.tensor([tokens], device="cuda", dtype=torch.long)
    combined = dict(features)
    combined["input_ids"] = torch.cat((features["input_ids"], completion), dim=1)
    for name in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if name in features:
            fill = torch.full_like(completion, int(name == "attention_mask"), dtype=features[name].dtype)
            combined[name] = torch.cat((features[name], fill), dim=1)
    logits = model(**combined, logits_to_keep=len(tokens) + 1, use_cache=False).logits[0, :-1].float()
    check(logits.shape[0] == len(tokens), "回答位置没有对齐")
    return -torch.nn.functional.cross_entropy(logits / TEMPERATURE, completion[0], reduction="none")


def update(model, inputs, variants, optimizer, params):
    import torch
    active = [(f, g) for f, g in zip(inputs, variants, strict=True) if len({s["reward"] for s in g}) > 1]
    if not active:
        return None
    model.train()
    model.get_base_model().model.visual.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    optimizer.zero_grad(set_to_none=True)
    for features, group in active:
        rewards = torch.tensor([s["reward"] for s in group], dtype=torch.float32)
        advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)
        for s, adv in zip(group, advantages.tolist(), strict=True):
            if abs(adv) < 1e-6:
                continue
            logp = token_logps(model, features, s["tokens"])
            loss = -((logp - logp.detach()).exp() * adv).mean() / (len(active) * SAMPLES)
            loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    check(grad > 0, "LoRA 梯度为零")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return grad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sft", type=Path, default=ORIGINAL_SFT, help="已微调的 Qwen3.5-2B，默认用原实验 SFT")
    parser.add_argument("--embedder", type=Path, default=ORIGINAL_EMBEDDER, help="冻结的检索 LoRA，默认用原训练奖励模型")
    parser.add_argument("--ranker", type=str, default=str(ORIGINAL_RANKER), help="冻结的 BGE LoRA 目录，填 none 则使用未微调 BGE")
    parser.add_argument("--output", type=Path, default=RUNS / "grpo_sft_B")
    parser.add_argument("--block", type=int, default=8, help="每次更新用几张图")
    parser.add_argument("--limit", type=int, help="只取前 N 张，用于试跑")
    parser.add_argument("--check-models", action="store_true", help="只核对适配器文件与原实验指纹，不训练")
    args = parser.parse_args()
    ranker_path = None if args.ranker.lower() in ("", "none") else Path(args.ranker)
    models = [(args.sft, ORIGINAL_SFT), (args.embedder, ORIGINAL_EMBEDDER), (ranker_path, ORIGINAL_RANKER)]
    expected = read_json(RUNS / "grpo90_sft_B/config.json")["models"] if any(
        p is not None and p.resolve() == original.resolve() for p, original in models) else [None] * len(models)
    fingerprints = []
    for (path, original), recorded in zip(models, expected, strict=True):
        if path is None:
            fingerprints.append("base")
            if args.check_models:
                print("ranker: base (未微调 BGE)", flush=True)
            continue
        weights = path / "adapter_model.safetensors"
        check(weights.is_file() and (path / "adapter_config.json").is_file(), f"缺少 LoRA 权重或配置：{path}")
        fingerprint = digest(weights)
        if path.resolve() == original.resolve():
            check(fingerprint == recorded, f"权重与原 GRPO 训练记录不符：{path}")
        fingerprints.append(fingerprint)
        if args.check_models:
            print(f"{path}: {fingerprint}", flush=True)
    if args.check_models:
        return
    import torch

    docs = load_docs()
    rows = load_labels(TRAIN_LABELS, docs)
    random.Random(SEED).shuffle(rows)
    rows = rows[:args.limit] if args.limit else rows
    index = load_index(docs)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(count=len(rows), seed=SEED, samples=SAMPLES, lr=LR, block=args.block, temperature=TEMPERATURE,
                  sft=fingerprints[0], embedder=fingerprints[1], ranker=fingerprints[2])
    if (args.output / "config.json").exists():
        check(read_json(args.output / "config.json") == config, "输出目录里是另一套配置，请换 --output")
    save_json(args.output / "config.json", config)
    if (args.output / "summary.json").exists():
        print("已完成", read_json(args.output / "summary.json"))
        return

    wait_gpu(budget_gib=12)
    processor, model = load_student(args.sft)
    for key, param in model.named_parameters():
        param.requires_grad_("lora_" in key and ".visual." not in key)
    model.peft_config["default"].inference_mode = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    start, stats = 0, Counter()
    resume = args.output / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        start, stats = state["offset"], Counter(state["stats"])
        with torch.no_grad():
            for key, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(state["weights"][key])
        optimizer.load_state_dict(state["optimizer"])
    print(f"从 {start}/{len(rows)} 开始", flush=True)
    encoder = Encoder(args.embedder, device="cpu")
    tokenizer, ranker = load_bge_ranker(ranker_path)
    release()

    started = time.monotonic()
    for i in range(start, len(rows), args.block):
        batch = rows[i:i + args.block]
        inputs, variants = [], []
        for j, row in enumerate(batch, i):
            guard()
            features, group = rollout(model, processor, row, j)
            inputs.append(features)
            variants.append(group)
        reward(batch, variants, encoder, index, tokenizer, ranker, docs)
        guard()
        grad = update(model, inputs, variants, optimizer, params)
        stats["updates"] += grad is not None
        for group in variants:
            stats["images"] += 1
            stats["mixed_reward"] += len({s["reward"] for s in group}) > 1
            for s in group:
                stats["sets"] += 1
                stats["invalid"] += not s["queries"]
                stats["candidate_hits"] += (s["rank"] or 999) <= 10
                stats["top3"] += (s["bge_rank"] or 999) <= 3
        end = i + len(batch)
        state = dict(offset=end, stats=dict(stats), optimizer=optimizer.state_dict(),
                     weights={k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad})
        torch.save(state, args.output / "resume.tmp")
        (args.output / "resume.tmp").replace(resume)
        elapsed = time.monotonic() - started
        print(f"完成 {end}/{len(rows)}，更新 {stats['updates']} 次，grad={grad}，"
              f"单套召回 {stats['candidate_hits']}/{stats['sets']}，单套重排 Top3 {stats['top3']}/{stats['sets']}，"
              f"预计剩余 {elapsed * (len(rows) - end) / (end - start) / 60:.1f} 分钟", flush=True)
    check(stats["updates"] > 0, "所有奖励都相同，没有产生更新")
    save_student(model, processor, args.output / "final")
    save_json(args.output / "summary.json", dict(stats))
    resume.unlink()
    print("完成", dict(stats), "权重在", args.output / "final", flush=True)


if __name__ == "__main__":
    main()
