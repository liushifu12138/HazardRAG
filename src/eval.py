"""在测试集（或验证集）上评估融合后的两个模型。

    python src/eval.py
    python src/eval.py --split validation
    python src/eval.py --output eval_test.json

流程：
1. models/qwen3.5-2b-hazard 看图片和隐患名称，生成 3 条检索词；
2. models/qwen3-vl-embedding-2b-hazard 检索每条 Top10 法规，并从训练集匹配 3 条相似历史案例；
3. models/qwen3.5-2b-hazard（启用 FLA 线性注意力）对合并候选池做 Listwise 重排，统计 Top1/Top3/Top5。
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

import core as c
import infer

SPLITS = {"test": c.TEST_LABELS, "validation": c.VAL_LABELS}


def enable_fla(model):
    sys.path.insert(0, str(c.THIRD_PARTY / "fla"))
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    layers = [m for m in model.modules() if callable(getattr(m, "chunk_gated_delta_rule", None))]
    for layer in layers:
        layer.chunk_gated_delta_rule = chunk_gated_delta_rule
    return len(layers)


def load_vlm(use_fla=False):
    processor = AutoProcessor.from_pretrained(c.HAZARD_MODEL, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 1280 * 1280}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        c.HAZARD_MODEL, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    if use_fla:
        n = enable_fla(model)
        print(f"已启用 FLA 线性注意力（{n} 层）", flush=True)
    return processor, model


def generate_all(rows):
    processor, model = load_vlm(use_fla=False)
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    results = []
    started = time.monotonic()
    try:
        for i, row in enumerate(rows, 1):
            image = infer.photo(c.ROOT / "hazard_dataset" / row["split"] / row["image"])
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": c.student_text(row["hazard_name"])}]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True, enable_thinking=False).to("cuda")
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=256, do_sample=False, eos_token_id=eos)
            raw = processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            results.append((c.strict_queries(raw), raw))
            if i % 50 == 0 or i == len(rows):
                print(f"[1/3 生成检索词] {i}/{len(rows)} ({time.monotonic() - started:.1f}s)", flush=True)
    finally:
        del model, processor
        c.release()
    return results


def retrieve_all(rows, generated, docs):
    cases = infer.train_cases()
    train_names = list(dict.fromkeys(case["hazard_name"] for case in cases))
    eval_names = list(dict.fromkeys(row["hazard_name"].strip() for row in rows))
    all_names = list(dict.fromkeys(train_names + eval_names))
    all_queries = list(dict.fromkeys(q for queries, _ in generated if queries for q in queries))

    encoder = c.Encoder(model_path=c.HAZARD_EMBEDDER)
    index = c.load_index(docs)
    found = {}
    name_vecs = {}
    try:
        for start in range(0, len(all_queries), 32):
            batch = all_queries[start:start + 32]
            _, ids = index.search(np.ascontiguousarray(encoder.encode(batch), dtype=np.float32), 10)
            found.update(zip(batch, [[int(x) for x in row] for row in ids.tolist()], strict=True))
        for start in range(0, len(all_names), 32):
            batch = all_names[start:start + 32]
            vecs = encoder.encode(batch)
            name_vecs.update(zip(batch, vecs, strict=True))
    finally:
        del encoder
        c.release()

    case_matrix = np.stack([name_vecs[case["hazard_name"]] for case in cases])
    pools = []
    for row, (queries, _) in zip(rows, generated, strict=True):
        qvec = name_vecs[row["hazard_name"].strip()]
        scores = case_matrix @ qvec
        own_group = row.get("group_id")
        history = []
        for idx in np.argsort(-scores, kind="stable"):
            case = cases[int(idx)]
            if case["image_name"] == row["image_name"] or (own_group and case["group_id"] == own_group):
                continue
            history.append(dict(case, score=float(scores[idx])))
            if len(history) == 3:
                break
        lists = [found[q] for q in queries] if queries else []
        history_ids = [case["clause_id"] for case in history]
        pool = list(dict.fromkeys(history_ids + [cid for group in lists for cid in group]))
        random.Random(f"{infer.SEED}/0/{row['image_name']}").shuffle(pool)
        pools.append((lists, history, pool))
    print(f"[2/3 检索与历史案例] 完成 {len(rows)} 张", flush=True)
    return pools


def rerank_all(rows, pools, docs):
    processor, model = load_vlm(use_fla=True)
    ranked_ids = []
    started = time.monotonic()
    try:
        for i, (row, (_, history, pool)) in enumerate(zip(rows, pools, strict=True), 1):
            image_path = c.ROOT / "hazard_dataset" / row["split"] / row["image"]
            scores = infer.rerank(processor, model, image_path, row["hazard_name"], pool, history, docs)
            order = scores.argsort(descending=True).tolist()
            ranked_ids.append([pool[idx] for idx in order])
            if i % 50 == 0 or i == len(rows):
                print(f"[3/3 重排] {i}/{len(rows)} ({time.monotonic() - started:.1f}s)", flush=True)
    finally:
        del model, processor
        c.release()
    return ranked_ids


def evaluate(split, limit=None, output=None):
    docs = c.load_docs()
    rows = [dict(r, split=split) for r in c.load_labels(SPLITS[split], docs)]
    if limit:
        rows = rows[:limit]
    total = len(rows)

    generated = generate_all(rows)
    pools = retrieve_all(rows, generated, docs)
    ranked = rerank_all(rows, pools, docs)

    valid_queries = sum(1 for q, _ in generated if q)
    q_hits = {k: 0 for k in (1, 3, 5, 10)}
    h_hits = {k: 0 for k in (1, 3, 5, 10)}
    r_hits = {k: 0 for k in (1, 3, 5)}
    details = []

    for row, (queries, raw), (lists, history, pool), order in zip(rows, generated, pools, ranked, strict=True):
        gold = int(row["clause_id"])
        hist_ids = {case["clause_id"] for case in history}
        for k in (1, 3, 5, 10):
            in_q = any(gold in group[:k] for group in lists)
            if in_q:
                q_hits[k] += 1
            if in_q or gold in hist_ids:
                h_hits[k] += 1
        for k in (1, 3, 5):
            if gold in order[:k]:
                r_hits[k] += 1
        details.append(dict(
            image_name=row["image_name"],
            hazard_name=row["hazard_name"],
            gold_clause_id=gold,
            queries=queries,
            raw_queries=None if queries else raw,
            history_clause_ids=[case["clause_id"] for case in history],
            top5_clause_ids=order[:5],
            hit_top1=gold in order[:1],
            hit_top3=gold in order[:3],
            hit_top5=gold in order[:5],
        ))

    summary = dict(
        split=split,
        total=total,
        valid_queries=valid_queries,
        query_recall={f"top{k}": q_hits[k] for k in (1, 3, 5, 10)},
        query_plus_history_recall={f"top{k}": h_hits[k] for k in (1, 3, 5, 10)},
        rerank={f"top{k}": r_hits[k] for k in (1, 3, 5)},
    )

    print(f"\n===== {split} 评估结果（共 {total} 张）=====")
    print(f"有效检索词：{valid_queries}/{total}（{valid_queries / total:.2%}）")
    print("仅检索词召回：" + "  ".join(f"Top{k} {q_hits[k]}/{total} ({q_hits[k]/total:.2%})" for k in (1, 3, 5, 10)))
    print("检索词+历史案例：" + "  ".join(f"Top{k} {h_hits[k]}/{total} ({h_hits[k]/total:.2%})" for k in (1, 3, 5, 10)))
    print("Listwise 重排：" + "  ".join(f"Top{k} {r_hits[k]}/{total} ({r_hits[k]/total:.2%})" for k in (1, 3, 5)))

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(summary=summary, items=details), ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print("已保存：", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("test", "validation"), default="test", help="评估划分，默认 test（300 张）")
    parser.add_argument("--limit", type=int, help="只评估前 N 张，用于快速验证")
    parser.add_argument("--output", type=Path, help="把汇总与逐图结果保存为 JSON")
    args = parser.parse_args()
    evaluate(args.split, args.limit, args.output)


if __name__ == "__main__":
    main()
