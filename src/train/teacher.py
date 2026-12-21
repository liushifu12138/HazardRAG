"""用检索模型检查已有教师检索词的 Top3/Top10。

    python src/train/teacher.py
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import argparse
import fcntl
from pathlib import Path

from core import (RUNS, Encoder, load_docs, load_index, read_jsonl, release, save_json, search, wait_gpu, write_jsonl)

OUT = RUNS / "teacher_queries90"
EMBED_LORA = RUNS / "embed90_queries/epoch-3"


def score(out, embedder, docs):
    rows = read_jsonl(out / "train.jsonl")
    index = load_index(docs)
    wait_gpu()
    encoder = Encoder(embedder)
    found = search(encoder, index, [q for r in rows for q in r["queries"]])
    del encoder
    release()
    result = []
    for r in rows:
        lists = [found[q] for q in r["queries"]]
        ranks = [seq.index(r["clause_id"]) + 1 if r["clause_id"] in seq else None for seq in lists]
        result.append(dict(image_name=r["image_name"], hazard_name=r["hazard_name"], clause_id=r["clause_id"],
                           queries=r["queries"], top10_per_query=lists, ranks=ranks))
    write_jsonl(out / "retrieval.jsonl", result)
    write_jsonl(out / "miss_top10.jsonl", [x for x in result if not any(x["ranks"])])
    summary = dict(model=str(embedder), total=len(result))
    for k in (3, 10):
        hits = [[n is not None and n <= k for n in x["ranks"]] for x in result]
        first = sum(any(h[:2]) for h in hits)
        any3 = sum(any(h) for h in hits)
        summary[str(k)] = dict(first_two=first, any_three=any3, extra_third=any3 - first,
                               slots=[sum(c) for c in zip(*hits)])
        print(f"每组 Top{k}，前两组命中 {first}，第三组额外找回 {any3 - first}，"
              f"合计 {any3}/{len(result)}（{any3 / len(result):.2%}）", flush=True)
    save_json(out / "recall.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--embedder", type=Path, default=EMBED_LORA)
    args = parser.parse_args()
    docs = load_docs()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        score(args.output, args.embedder, docs)


if __name__ == "__main__":
    main()
