"""用自己的法规文档完成切片和向量入库。

    python src/prepare.py
    python src/prepare.py --docs hazard_dataset/docs

步骤：
1. 读取 hazard_dataset/docs 下的法规文档并切片；
2. 用检索模型把切片编码成向量，写入 FAISS 索引。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import build_index
import chunk_docs
import core as c


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", type=Path, default=c.DOCS, help="原始法规文档目录，默认 hazard_dataset/docs")
    parser.add_argument("--model", type=Path, help="向量模型目录，默认优先使用融合后的检索模型")
    parser.add_argument("--skip-chunk", action="store_true", help="已有切片时跳过文档切片，只重建向量库")
    args = parser.parse_args()

    if args.skip_chunk:
        c.check(c.META.is_file(), "找不到切片文件：" + str(c.META))
    else:
        chunk_docs.chunk_docs(args.docs, c.META)
    build_index.build_index(c.META, c.FAISS_INDEX, build_index.choose_model(args.model))
    print("数据准备完成。接下来可以运行 python src/infer.py", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("错误：" + str(exc), file=sys.stderr)
        raise SystemExit(1) from None
