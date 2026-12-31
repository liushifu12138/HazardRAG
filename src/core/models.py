"""检索编码器、检索词解析、训练用模型加载与 GPU 占用检查。"""
import gc
import json
import os
import subprocess
import time
from pathlib import Path

from core.config import (EMBED_INSTRUCTION, EMBED_MODEL, LORA_TARGETS, PROJECTOR_SUFFIXES, RERANKER_MODEL,
                         STUDENT_MODEL, STUDENT_PROMPT)
from core.data import check, picture


# ---------- GPU 占用检查 ----------

def smi(flag):
    return subprocess.check_output(["nvidia-smi", "-i", "0", "--query-" + flag, "--format=csv,noheader,nounits"],
                                   text=True, timeout=20).strip()


def kb_only():
    for pid in set(smi("compute-apps=pid").splitlines()) - {str(os.getpid())}:
        try:
            proc = Path("/proc") / pid
            if (proc / "cwd").resolve() != Path("/root/lsf/kb") or \
                    b"knowledge/api/knowledge_api.py" not in (proc / "cmdline").read_bytes():
                return False
        except OSError:
            return False
    return True


def gpu_state():
    return tuple(map(int, smi("gpu=memory.free,utilization.gpu").split(",")))


def wait_gpu(budget_gib=9):
    good = 0
    while good < 3:
        free, util = gpu_state()
        good = good + 1 if free >= 14000 and util < 10 and kb_only() else 0
        if good < 3:
            print(f"等待可用 GPU，空余 {free} MiB，利用率 {util}%，空闲检查 {good}/3", flush=True)
            time.sleep(10)
    import torch
    torch.cuda.set_per_process_memory_fraction(
        budget_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)


def guard():
    if not kb_only() or gpu_state()[0] < 4000:
        raise RuntimeError("GPU 有新任务或可用显存不足，已停止，重跑原命令可续跑")


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


# ---------- 检索词格式 ----------

def checked_queries(value):
    if not isinstance(value, dict) or set(value) != {"queries"}:
        return None
    queries = value["queries"]
    if not isinstance(queries, list) or len(queries) != 3:
        return None
    if any(not isinstance(q, str) or not q.strip() or len(q) > 120 or "\n" in q for q in queries):
        return None
    queries = [" ".join(q.split()) for q in queries]
    return queries if len(set(queries)) == 3 else None


def strip_fence(text):
    text = (text or "").strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    return text


def strict_queries(text):
    """学生模型输出：必须是合法 JSON。"""
    try:
        return checked_queries(json.loads(strip_fence(text)))
    except (TypeError, ValueError):
        return None


def answer_text(queries):
    return json.dumps({"queries": queries}, ensure_ascii=False, indent=2)


def student_text(hazard_name):
    name = str(hazard_name or "").strip()
    return f"隐患描述：{name}\n{STUDENT_PROMPT}" if name else STUDENT_PROMPT


def enable_fla(model):
    """若已安装 flash-linear-attention，则替换线性注意力内核。未安装时保持默认实现。"""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError:
        print("未安装 flash-linear-attention，使用默认注意力实现", flush=True)
        return 0
    layers = [module for module in model.modules() if callable(getattr(module, "chunk_gated_delta_rule", None))]
    for layer in layers:
        layer.chunk_gated_delta_rule = chunk_gated_delta_rule
    if layers:
        print(f"已启用 FLA 线性注意力（{len(layers)} 层）", flush=True)
    return len(layers)


# ---------- 检索模型 ----------

class Encoder:
    """Qwen3-VL-Embedding 文本编码器，可挂检索 LoRA。取最后一个 token 的隐状态并归一化。"""

    def __init__(self, lora=None, trainable=False, device="cuda", model_path=None):
        import torch
        from transformers import AutoProcessor, Qwen3VLModel
        source = Path(model_path) if model_path else EMBED_MODEL
        self.processor = AutoProcessor.from_pretrained(source, local_files_only=True)
        self.processor.tokenizer.padding_side = "right"
        self.model = Qwen3VLModel.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").to(device)
        if lora:
            if model_path:
                raise ValueError("合并后的检索模型不能再挂 LoRA")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(lora), is_trainable=trainable)
        self.model.train(trainable)

    def vectors(self, texts):
        import torch
        chats = [[{"role": "system", "content": [{"type": "text", "text": EMBED_INSTRUCTION}]},
                  {"role": "user", "content": [{"type": "text", "text": t}]}] for t in texts]
        prompts = self.processor.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
        device = next(self.model.parameters()).device
        batch = self.processor(text=prompts, padding=True, truncation=False, return_tensors="pt").to(device)
        states = self.model(**batch, use_cache=False).last_hidden_state
        last = batch["attention_mask"].sum(1) - 1
        return torch.nn.functional.normalize(states[torch.arange(len(texts), device=device), last].float(), dim=-1)

    def encode(self, texts):
        import torch
        with torch.inference_mode():
            return self.vectors(texts).cpu().numpy()


def search(encoder, index, queries, k=10):
    """{检索词: [法规 ID × k]}，每 32 条一批。"""
    import numpy as np
    found = {}
    queries = list(dict.fromkeys(queries))
    for start in range(0, len(queries), 32):
        guard()
        batch = queries[start:start + 32]
        _, ids = index.search(np.ascontiguousarray(encoder.encode(batch), dtype=np.float32), k)
        found.update(zip(batch, ids.tolist(), strict=True))
    return found


# ---------- 训练用模型（LoRA 学生模型与 BGE 奖励模型） ----------

def check_adapter(adapter):
    from safetensors import safe_open
    weights = Path(adapter) / "adapter_model.safetensors"
    check(weights.is_file(), f"找不到适配器权重：{weights}")
    with safe_open(weights, framework="pt") as f:
        keys = set(f.keys())
    missing = [s for s in PROJECTOR_SUFFIXES if not any(k.endswith(s) for k in keys)]
    check(not missing, f"{adapter} 缺少视觉投影层权重：{missing}")


def load_student(adapter=None, trainable=False):
    """adapter 为空且 trainable 时新建 LoRA（语言层 + 视觉投影层），否则加载已有适配器。"""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    processor = AutoProcessor.from_pretrained(STUDENT_MODEL, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 1280 * 1280}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        STUDENT_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda")
    if adapter:
        check_adapter(adapter)
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
        merger = model.base_model.model.model.visual.merger
        check(getattr(merger, "active_adapters", None) and hasattr(merger, "modules_to_save"),
              "适配器里的视觉投影层没有激活")
    elif trainable:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=LORA_TARGETS, modules_to_save=["model.visual.merger"]))
    model.train(trainable)
    return processor, model


def student_inputs(processor, row):
    content = [{"type": "image", "image": picture(row["image_name"])},
               {"type": "text", "text": student_text(row["hazard_name"])}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                         add_generation_prompt=True, enable_thinking=False).to("cuda")


def student_generate(processor, model, inputs):
    import torch
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False, eos_token_id=eos)
    answer = processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return strict_queries(answer)


def save_student(model, processor, dest):
    model.save_pretrained(dest, save_embedding_layers=False)
    processor.save_pretrained(dest)
    check_adapter(dest)


def load_bge_ranker(adapter, device="cpu"):
    """加载冻结的 BGE 文本重排器。传入适配器目录时再挂上已微调 LoRA。"""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_MODEL, local_files_only=True, dtype=torch.bfloat16)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return tokenizer, model.to(device).eval()


def bge_scores(pairs, tokenizer, ranker, *, progress=False):
    """输入（隐患名称，法规原文），返回 BGE 的相关性 logit。"""
    import math
    import torch

    scores = {}
    ordered = sorted(dict.fromkeys(pairs), key=lambda p: len(p[1]))
    device = next(ranker.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(ordered), 12):
            batch = ordered[start:start + 12]
            if progress and start % 240 == 0 and device.type == "cuda":
                guard()
            tokens = tokenizer([p[0] for p in batch], [p[1] for p in batch], padding=True,
                               truncation="only_second", max_length=1024, return_tensors="pt").to(device)
            values = ranker(**tokens).logits.float().flatten().tolist()
            check(all(map(math.isfinite, values)), "BGE 打分异常")
            scores.update(zip(batch, values, strict=True))
            if progress and (start % 480 == 0 or start + len(batch) == len(ordered)):
                print(f"BGE 打分 {start + len(batch)}/{len(ordered)} 对", flush=True)
    return scores
