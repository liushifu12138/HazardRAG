"""把法规切片编码成向量，写入 FAISS 索引。

    python src/build_index.py
    python src/build_index.py --model models/qwen3-vl-embedding-2b-hazard

默认读取 hazard_dataset/regulations/regulations_meta.jsonl，
写出 hazard_dataset/regulations/regulations.faiss。
向量已做 L2 归一化，索引使用内积检索，等价于余弦相似度。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import core as c


def choose_model(explicit=None):
    if explicit:
        path = Path(explicit)
        c.check(path.is_dir(), "找不到向量模型：" + str(path))
        return path
    if c.HAZARD_EMBEDDER.is_dir():
        return c.HAZARD_EMBEDDER
    if c.EMBED_MODEL.is_dir():
        return c.EMBED_MODEL
    raise RuntimeError(
        "找不到向量模型。请先下载到 models/qwen3-vl-embedding-2b-hazard，"
        "或用 --model 指定目录"
    )


def build_index(meta_path, output, model_path, batch_size=32):
    import faiss

    rows = c.read_jsonl(meta_path)
    c.check(rows, "切片文件为空：" + str(meta_path))
    ids = [int(row["id"]) for row in rows]
    texts = [row["chunk_text"] for row in rows]
    c.check(len(ids) == len(set(ids)), "切片 ID 有重复")

    print("加载向量模型：", model_path, flush=True)
    encoder = c.Encoder(model_path=model_path)
    vectors = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            vectors.append(encoder.encode(batch))
            done = min(start + batch_size, len(texts))
            if done == len(texts) or done % (batch_size * 10) == 0:
                print(f"编码 {done}/{len(texts)}", flush=True)
    finally:
        del encoder
        c.release()

    matrix = np.ascontiguousarray(np.concatenate(vectors), dtype=np.float32)
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(matrix.shape[1]))
    index.add_with_ids(matrix, np.asarray(ids, dtype=np.int64))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output))
    print(f"已写入 {output}，共 {index.ntotal} 条，维度 {matrix.shape[1]}", flush=True)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", type=Path, default=c.META, help="切片文件，默认 hazard_dataset/regulations/regulations_meta.jsonl")
    parser.add_argument("--output", type=Path, default=c.FAISS_INDEX, help="FAISS 索引输出路径")
    parser.add_argument("--model", type=Path, help="向量模型目录，默认优先使用融合后的检索模型")
    parser.add_argument("--batch-size", type=int, default=32, help="编码批大小，默认 32")
    args = parser.parse_args()
    c.check(args.meta.is_file(), "找不到切片文件：" + str(args.meta) + "，请先运行 python src/chunk_docs.py")
    build_index(args.meta, args.output, choose_model(args.model), args.batch_size)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("错误：" + str(exc), file=sys.stderr)
        raise SystemExit(1) from None
