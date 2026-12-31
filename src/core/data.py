"""标注、图片、法规原文和 FAISS 索引读写。"""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

from core.config import FAISS_INDEX, IMAGE_DIRS, META


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def save_json(path, value):
    atomic(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def write_jsonl(path, rows):
    atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_config(path, config):
    """首次运行写入配置；再次运行时配置必须一致，避免把两套设置的结果混在一个目录里。"""
    if path.exists():
        check(read_json(path) == config, f"{path.parent} 里已有另一套配置的结果，请换一个输出目录")
    save_json(path, config)


_images = {}


def image_path(name):
    if not _images:
        for folder in IMAGE_DIRS:
            if folder.is_dir():
                for p in folder.iterdir():
                    _images.setdefault(p.name, p)
    check(name in _images, "找不到图片：" + name)
    return _images[name]


def load_docs():
    check(META.is_file(), f"找不到法规切片：{META}，请先运行 python src/prepare.py")
    return {int(r["id"]): r["chunk_text"] for r in read_jsonl(META)}


def load_labels(path, docs):
    rows = read_jsonl(path)
    check(len({r["image_name"] for r in rows}) == len(rows), f"{path} 有重复图片")
    for r in rows:
        check(docs[int(r["clause_id"])].strip() == r["clause_text"].strip(), "标注和法规切片不一致：" + r["image_name"])
        image_path(r["image_name"])
    return rows


def load_index(docs):
    import faiss
    check(FAISS_INDEX.is_file(), f"找不到法规向量库：{FAISS_INDEX}，请先运行 python src/prepare.py")
    index = faiss.read_index(str(FAISS_INDEX))
    check(faiss.vector_to_array(index.id_map).tolist() == list(docs), "法规索引和 ID 列表不一致")
    faiss.omp_set_num_threads(2)
    return index


def doc_bank(index):
    """法规向量（与 ID 顺序一致），用于检索模型训练时的对比损失。"""
    import faiss
    return faiss.downcast_index(index.index).reconstruct_n(0, index.ntotal)


def picture(name, longest=None):
    with Image.open(image_path(name)) as raw:
        photo = ImageOps.exif_transpose(raw).convert("RGB")
    if longest:
        photo.thumbnail((longest, longest))
    return photo
