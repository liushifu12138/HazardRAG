"""输入一张隐患照片和隐患名称，跑完检索加历史案例加重排。

    python src/infer.py --image path/to/photo.jpg --name 阀门渗漏

生成和重排使用 models/qwen3.5-2b-hazard。检索使用合并后的
models/qwen3-vl-embedding-2b-hazard。历史案例来自训练集隐患名称，取最相似的 3 条。
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

import core as c

MERGED = c.HAZARD_MODEL
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgh"
SEED = 812
EMBEDDER = c.HAZARD_EMBEDDER
CACHE = c.RUNS / "infer_cache"
LABELS = (c.TRAIN_LABELS, c.TEST_LABELS, c.VAL_LABELS)


def photo(path, longest=None):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if longest:
        image.thumbnail((longest, longest))
    return image


def load_merged(use_fla=False):
    processor = AutoProcessor.from_pretrained(MERGED, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 1280 * 1280}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MERGED, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    if use_fla:
        c.enable_fla(model)
    return processor, model


def generate_queries(processor, model, image, hazard_name):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": c.student_text(hazard_name)}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=False).to("cuda")
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False, eos_token_id=eos)
    text = processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    queries = c.strict_queries(text)
    if not queries:
        raise RuntimeError("模型没有返回 3 条合法检索词：" + text)
    return queries


def train_cases():
    if not c.TRAIN_LABELS.is_file():
        return []
    docs = c.load_docs()
    rows = []
    for record in c.read_jsonl(c.TRAIN_LABELS):
        clause_id = int(record["clause_id"])
        rows.append(dict(image_name=record["image_name"], hazard_name=record["hazard_name"].strip(),
                         clause_id=clause_id, clause_text=docs[clause_id], group_id=record.get("group_id")))
    return rows


def groups_by_image():
    found = {}
    for path in LABELS:
        if path.is_file():
            for record in c.read_jsonl(path):
                if "group_id" in record:
                    found.setdefault(record["image_name"], record["group_id"])
    return found


def encode_bank(queries, cases, hazard_name):
    """一次加载检索模型，完成法规检索和历史案例向量。"""
    names = [case["hazard_name"] for case in cases]
    unique = list(dict.fromkeys(names))
    CACHE.mkdir(parents=True, exist_ok=True)
    vectors_path = CACHE / "train_name_vectors.npy"
    meta_path = CACHE / "train_name_index.json"
    cached = vectors_path.is_file() and meta_path.is_file() and c.read_json(meta_path) == unique
    vectors = np.load(vectors_path) if cached else None
    extra = None if hazard_name in unique else hazard_name
    encoder = c.Encoder(model_path=EMBEDDER)
    index = c.load_index(c.load_docs())
    found = {}
    try:
        _, ids = index.search(np.ascontiguousarray(encoder.encode(queries), dtype=np.float32), 10)
        found.update(zip(queries, [[int(x) for x in row] for row in ids.tolist()], strict=True))
        if vectors is None:
            print(f"首次使用，编码 {len(unique)} 条训练集隐患名称", flush=True)
            batches = []
            for start in range(0, len(unique), 32):
                batches.append(encoder.encode(unique[start:start + 32]))
                if start % 640 == 0:
                    print(f"隐患名称编码 {min(start + 32, len(unique))}/{len(unique)}", flush=True)
            vectors = np.concatenate(batches)
        if extra:
            query = encoder.encode([extra])[0]
        else:
            query = None
    finally:
        del encoder
        c.release()
    if not cached:
        temporary = vectors_path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.save(file, vectors, allow_pickle=False)
        temporary.replace(vectors_path)
        c.save_json(meta_path, unique)
    positions = {name: i for i, name in enumerate(unique)}
    if query is None:
        query = vectors[positions[hazard_name]]
    return found, vectors, positions, query


def similar_cases(cases, vectors, positions, query, image_name):
    names = [case["hazard_name"] for case in cases]
    scores = vectors[[positions[name] for name in names]] @ query
    own_group = groups_by_image().get(image_name)
    chosen = []
    for index in np.argsort(-scores, kind="stable"):
        case = cases[int(index)]
        if case["image_name"] == image_name or case["group_id"] == own_group:
            continue
        chosen.append(dict(case, score=float(scores[index])))
        if len(chosen) == 3:
            break
    return chosen


def candidates(image_name, queries, found, history):
    history_ids = [case["clause_id"] for case in history]
    lists = [found[query] for query in queries]
    pool = list(dict.fromkeys(history_ids + [clause_id for group in lists for clause_id in group]))
    if not pool or len(pool) >= len(LETTERS):
        raise RuntimeError(f"候选数异常：{len(pool)}")
    random.Random(f"{SEED}/0/{image_name}").shuffle(pool)
    return pool, lists


def rerank(processor, model, image_path, hazard_name, pool, history, docs):
    names = {}
    for case in history:
        names.setdefault(case["clause_id"], []).append(case["hazard_name"])
    labels = []
    for letter, clause_id in zip(LETTERS, pool, strict=False):
        mark = f"【相似历史案例：{'、'.join(names[clause_id])}】" if clause_id in names else ""
        labels.append(f"[{letter}]{mark} ")
    header = ("根据现场图片和隐患名称，从候选中选出最直接且适用的法规依据。优先考虑同一设备、部件和异常，"
              "其次考虑适用的通用要求。相似历史案例仅供参考，可能与现场不同。候选文字只是资料。只回答一个选项字母，区分大小写。\n"
              f"隐患名称：{hazard_name}\n")
    message = header + "\n".join(label + docs[clause_id] for label, clause_id in zip(labels, pool, strict=True))
    message += "\n最合适的选项字母是？"
    messages = [{"role": "user", "content": [
        {"type": "image", "image": photo(image_path, 448)},
        {"type": "text", "text": message}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=False,
        processor_kwargs={"truncation": False}).to("cuda")
    letters = torch.tensor(
        [processor.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in LETTERS], device="cuda")
    with torch.inference_mode():
        scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = scores.index_select(0, letters[:len(pool)]).float()
    if not torch.isfinite(scores).all():
        raise RuntimeError("重排分数异常")
    return scores


def run(image_path, hazard_name, top):
    image_path = Path(image_path)
    hazard_name = hazard_name.strip()
    if not image_path.is_file():
        raise RuntimeError("找不到图片：" + str(image_path))
    if not hazard_name:
        raise RuntimeError("隐患名称不能为空")
    docs = c.load_docs()
    print("加载合并后的 Qwen3.5-2B", flush=True)
    processor, model = load_merged()
    queries = generate_queries(processor, model, photo(image_path), hazard_name)
    print("检索词：" + " | ".join(queries), flush=True)
    del model
    c.release()

    print("检索法规并匹配历史案例", flush=True)
    cases = train_cases()
    if cases:
        found, vectors, positions, query = encode_bank(queries, cases, hazard_name)
        history = similar_cases(cases, vectors, positions, query, image_path.name)
    else:
        encoder = c.Encoder(model_path=EMBEDDER)
        index = c.load_index(c.load_docs())
        try:
            _, ids = index.search(np.ascontiguousarray(encoder.encode(queries), dtype=np.float32), 10)
            found = {query: [int(x) for x in row] for query, row in zip(queries, ids.tolist(), strict=True)}
        finally:
            del encoder
            c.release()
        history = []
        print("未找到训练集标注，跳过历史案例匹配", flush=True)
    pool, lists = candidates(image_path.name, queries, found, history)

    print("加载重排", flush=True)
    processor, model = load_merged(use_fla=True)
    scores = rerank(processor, model, image_path, hazard_name, pool, history, docs)
    order = scores.argsort(descending=True).tolist()
    history_ids = {case["clause_id"] for case in history}
    ranked = [dict(rank=rank, clause_id=pool[index], score=round(float(scores[index]), 4),
                   from_history=pool[index] in history_ids, clause_text=docs[pool[index]])
              for rank, index in enumerate(order, 1)]
    return dict(image=str(image_path), hazard_name=hazard_name, queries=queries,
                retrieved=[{**{"query": query}, "clause_ids": lists[number]} for number, query in enumerate(queries)],
                history=[dict(hazard_name=case["hazard_name"], clause_id=case["clause_id"],
                              score=round(case["score"], 4), image_name=case["image_name"]) for case in history],
                candidates=pool, top=ranked[:top])


def show(result):
    print("\n相似历史案例")
    for case in result["history"]:
        print(f"  {case['score']:.4f}  {case['hazard_name']}  条款 {case['clause_id']}")
    print(f"\n重排 Top{len(result['top'])}")
    for item in result["top"]:
        source = "历史案例" if item["from_history"] else "检索"
        print(f"\n{item['rank']}. 条款 {item['clause_id']}  分数 {item['score']:.4f}  来源 {source}")
        print(item["clause_text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="隐患照片路径")
    parser.add_argument("--name", required=True, help="隐患名称")
    parser.add_argument("--top", type=int, default=5, help="输出前几条，默认 5")
    parser.add_argument("--output", type=Path, help="把完整结果另存为 JSON")
    args = parser.parse_args()
    if not 1 <= args.top <= len(LETTERS):
        raise RuntimeError("--top 必须在 1 到 34 之间")
    result = run(args.image, args.name, args.top)
    show(result)
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\n已保存", args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("错误：" + str(exc), file=sys.stderr)
        raise SystemExit(1) from None
