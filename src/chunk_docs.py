"""把法规文档切成条款片段，写出 regulations_meta.jsonl。

    python src/chunk_docs.py
    python src/chunk_docs.py --docs hazard_dataset/docs --output hazard_dataset/regulations/regulations_meta.jsonl

支持 .txt / .md / .pdf / .docx。切片会尽量按章节、条款标题断开；单段过长时再按段落切开。
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import core as c

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".docx"}
HEADING = re.compile(
    r"^(?:"
    r"#{1,6}\s+\S|"
    r"第[一二三四五六七八九十百千零〇0-9]+[章节条款篇]\s*|"
    r"\d+(?:\.\d+){0,5}\s*\S|"
    r"[（(]?[一二三四五六七八九十]+[)）、.．]\s*\S"
    r")"
)
MAX_CHARS = 1200


def read_text(path):
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return path.read_text(encoding="utf-8-sig")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("读取 PDF 需要先安装：pip install pypdf") from exc
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml)
        texts = [node.text for node in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t") if node.text]
        return "\n".join(texts)
    raise RuntimeError("不支持的文件类型：" + path.name)


def normalize(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_long(text, max_chars=MAX_CHARS):
    if len(text) <= max_chars:
        return [text]
    parts, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        candidate = para if not buf else buf + "\n\n" + para
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            parts.append(buf)
        if len(para) <= max_chars:
            buf = para
            continue
        for start in range(0, len(para), max_chars):
            piece = para[start:start + max_chars].strip()
            if piece:
                parts.append(piece)
        buf = ""
    if buf:
        parts.append(buf)
    return parts


def heading_only(block):
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    return bool(lines) and all(HEADING.match(line) for line in lines)


def split_document(text):
    lines = normalize(text).splitlines()
    blocks, buf = [], []
    for line in lines:
        stripped = line.strip()
        if stripped and HEADING.match(stripped) and buf:
            blocks.append("\n".join(buf).strip())
            buf = [stripped]
        else:
            buf.append(line.rstrip())
    if buf:
        blocks.append("\n".join(buf).strip())

    merged, pending = [], ""
    for block in blocks:
        if not block:
            continue
        if pending:
            block = pending + "\n" + block
            pending = ""
        if heading_only(block):
            pending = block
            continue
        merged.append(block)
    if pending:
        merged.append(pending)

    chunks = []
    for block in merged:
        chunks.extend(split_long(block))
    return [chunk for chunk in chunks if chunk.strip()]


def with_title(title, chunk):
    chunk = chunk.strip()
    if chunk.startswith(title):
        return chunk
    return title + "\n" + chunk


def collect_files(docs_dir):
    files = [path for path in sorted(docs_dir.rglob("*")) if path.is_file() and path.suffix.lower() in SUPPORTED]
    c.check(files, f"{docs_dir} 里没有可切片的文档，请放入 .txt / .md / .pdf / .docx")
    return files


def chunk_docs(docs_dir, output, start_id=1):
    docs_dir = Path(docs_dir)
    output = Path(output)
    c.check(docs_dir.is_dir(), "找不到文档目录：" + str(docs_dir))
    rows = []
    next_id = start_id
    for path in collect_files(docs_dir):
        title = path.stem
        chunks = split_document(read_text(path))
        c.check(chunks, "文档没有切出有效内容：" + str(path))
        for index, chunk in enumerate(chunks):
            rows.append(dict(
                id=next_id,
                filename=path.name,
                chunk_index=index,
                chunk_text=with_title(title, chunk),
            ))
            next_id += 1
        print(f"{path.name}: {len(chunks)} 片", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    c.write_jsonl(output, rows)
    print(f"共 {len(rows)} 片，已写入 {output}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", type=Path, default=c.DOCS, help="原始法规文档目录，默认 hazard_dataset/docs")
    parser.add_argument("--output", type=Path, default=c.META, help="切片输出路径")
    parser.add_argument("--start-id", type=int, default=1, help="起始条款 ID，默认 1")
    args = parser.parse_args()
    chunk_docs(args.docs, args.output, args.start_id)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("错误：" + str(exc), file=sys.stderr)
        raise SystemExit(1) from None
