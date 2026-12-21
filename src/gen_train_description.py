"""给训练集每张图生成一句口语化 description，并写成一张表。

只处理 hazard_dataset/train/annotations.jsonl。模型看图片和 hazard_name，
写出比隐患名称稍口语的短描述，例如「阀门有渗漏」「阀门漏油了」。
已生成的图片会跳过，中断后重跑同一命令即可续上。

    /data/liushifu/ENTER/envs/ask/bin/python -u src/gen_train_description.py
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "hazard_dataset/train/annotations.jsonl"
IMAGE_DIR = ROOT / "hazard_dataset/train/images"
OUT_XLSX = ROOT / "hazard_dataset/train/train_descriptions.xlsx"
CACHE = ROOT / "runs/train_descriptions/cache.jsonl"
ENV_FILE = Path("/root/lsf/kb/.env")

PROMPT = """你是现场巡检记录员。请看着这张隐患照片，结合给出的隐患名称，写一句现场人员会随口说的短描述。

隐患名称：{hazard_name}

要求：
- 只写一句，稍微口语化，不要写成规范条文。
- 不要很长，一般几个字到十几个字。
- 意思要和隐患名称一致，但措辞要有一点区别，不要原样照抄隐患名称。
- 不要写法规、标准号、原因分析或整改建议。
- 只输出这一句描述，不要解释，不要加引号。

例如可以写成：阀门有渗漏、阀门漏油了、设备上有灰尘、电线杆上有鸟巢。"""

MAX_CHARS = 40
LONGEST = 1280


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_labels() -> list[dict]:
    rows = read_jsonl(LABELS)
    names = [r["image_name"] for r in rows]
    if len(rows) != 3650 or len(set(names)) != len(names):
        raise SystemExit(f"训练集标注数量异常：{len(rows)}")
    for row in rows:
        image = IMAGE_DIR / row["image_name"]
        if not image.is_file():
            raise SystemExit(f"找不到图片：{image}")
    return rows


def image_data_url(path: Path) -> str:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((LONGEST, LONGEST))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def clean_description(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", text).strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            text = str(obj.get("description") or obj.get("描述") or "").strip()
    text = text.strip().strip("\"'“”")
    text = re.sub(r"^(描述|description)\s*[:：]\s*", "", text, flags=re.I).strip()
    text = " ".join(text.split())
    return text


def accept(description: str, hazard_name: str) -> str | None:
    if not description or "\n" in description:
        return None
    if len(description) > MAX_CHARS:
        return None
    if description == hazard_name.strip():
        return None
    return description


class Client:
    def __init__(self, base_url: str, token: str, model: str, timeout: float):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.token = token
        self.model = model
        self.timeout = timeout

    def complete(self, image_url: str, hazard_name: str, retry_note: str = "") -> str:
        prompt = PROMPT.format(hazard_name=hazard_name)
        if retry_note:
            prompt += "\n" + retry_note
        body = {
            "model": self.model,
            "temperature": 0.6,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 400 and "chat_template_kwargs" in detail:
                body.pop("chat_template_kwargs", None)
                request = urllib.request.Request(
                    self.url,
                    data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            else:
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        message = ((payload.get("choices") or [{}])[0].get("message") or {})
        text = message.get("content") or ""
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        return str(text)


def generate_one(client: Client, row: dict) -> dict:
    image_url = image_data_url(IMAGE_DIR / row["image_name"])
    last = ""
    note = ""
    for attempt in range(1, 4):
        raw = client.complete(image_url, row["hazard_name"], note)
        description = accept(clean_description(raw), row["hazard_name"])
        if description:
            return {
                "image_name": row["image_name"],
                "hazard_name": row["hazard_name"],
                "description": description,
                "clause_id": int(row["clause_id"]),
                "clause_text": row["clause_text"],
            }
        last = clean_description(raw) or raw.strip()
        note = (
            f"上次输出不合格：{last[:40]}。"
            "请换一种更口语的说法，不要照抄隐患名称，不要超过40个字，只输出这一句。"
        )
        time.sleep(0.4 * attempt)
    raise RuntimeError(f"{row['image_name']} 三次都没有得到合格描述：{last[:80]}")


def write_table(rows: list[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    book = Workbook()
    sheet = book.active
    sheet.title = "训练集"
    headers = ["image_name", "hazard_name", "description", "clause_id", "clause_text"]
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")
    for row in rows:
        sheet.append([row[h] for h in headers])
    for col, width in zip("ABCDE", (14, 28, 28, 12, 80)):
        sheet.column_dimensions[col].width = width
    for row in sheet.iter_rows(min_row=2, max_col=5):
        for cell in row:
            cell.alignment = wrap
    sheet.auto_filter.ref = sheet.dimensions
    sheet.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".xlsx.tmp")
    book.save(tmp)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 张，0 表示全部训练集")
    parser.add_argument("--workers", type=int, default=4, help="并发请求数，默认 4")
    parser.add_argument("--output", type=Path, default=OUT_XLSX, help="输出的 xlsx 表")
    args = parser.parse_args()

    env = load_env(ENV_FILE)
    base_url = (env.get("HAZARD_LLM_BASE_URL") or env.get("REMOTE_LLM_URL") or "").strip()
    token = (env.get("HAZARD_LLM_TOKEN") or env.get("LLM_SERVICE_TOKEN") or "").strip()
    model = (env.get("HAZARD_LLM_MODEL") or env.get("LLM_MODEL") or "Qwen3.5-35B-A3B").strip()
    timeout = float(env.get("HAZARD_LLM_TIMEOUT") or 120)
    if not base_url or not token:
        raise SystemExit("未在 /root/lsf/kb/.env 找到 35B 地址或 token")

    labels = load_labels()
    if args.limit:
        labels = labels[: args.limit]
    cached = {r["image_name"]: r for r in read_jsonl(CACHE) if r.get("description")}
    todo = [r for r in labels if r["image_name"] not in cached]
    print(f"训练集 {len(labels)} 张，已有描述 {len(labels) - len(todo)}，待生成 {len(todo)}", flush=True)
    print(f"模型 {model}  地址 {base_url}", flush=True)

    client = Client(base_url, token, model, timeout)
    lock = threading.Lock()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    done = 0

    def work(row: dict) -> dict:
        return generate_one(client, row)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(work, row): row for row in todo}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    item = future.result()
                except Exception as exc:
                    failed.append(row["image_name"])
                    print(f"失败 {row['image_name']} {row['hazard_name']}：{exc}", flush=True)
                    continue
                with lock:
                    with CACHE.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    cached[item["image_name"]] = item
                    done += 1
                    if done == 1 or done % 20 == 0 or done == len(todo):
                        print(
                            f"进度 {done}/{len(todo)}  {item['image_name']}  "
                            f"{item['hazard_name']} -> {item['description']}",
                            flush=True,
                        )

    ready = []
    missing = []
    for row in labels:
        item = cached.get(row["image_name"])
        if not item or not item.get("description"):
            missing.append(row["image_name"])
            continue
        ready.append({
            "image_name": row["image_name"],
            "hazard_name": row["hazard_name"],
            "description": item["description"],
            "clause_id": int(row["clause_id"]),
            "clause_text": row["clause_text"],
        })
    if ready:
        write_table(ready, args.output)
        print(f"已写入 {len(ready)} 行：{args.output}", flush=True)
    if missing:
        raise SystemExit(f"还有 {len(missing)} 张没有描述，重跑同一命令会只补这些图。例如：{missing[:8]}")
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
