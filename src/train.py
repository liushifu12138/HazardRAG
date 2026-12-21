"""一键自动运行完整训练流程，最终产出两个可直接推理的融合模型目录：

    python src/train.py

完整 7 个阶段：
  1. 训练检索 LoRA（Qwen3-VL-Embedding-2B） -> runs/embed90_queries/epoch-3
  2. 教师检索词命中统计 -> runs/teacher_queries90/retrieval.jsonl
  3. 训练学生 SFT LoRA（Qwen3.5-2B） -> runs/sft_B_teacher90/final
  4. 训练 GRPO LoRA -> runs/grpo90_sft_B/final
  5. 训练 Listwise 重排 LoRA（启用 FLA） -> runs/listwise90/best.json
  6. 合并检索 LoRA 与查询/重排 LoRA -> models/qwen3-vl-embedding-2b-hazard & models/qwen3.5-2b-hazard
  7. 融合后 80 步混合修复微调 -> 写回最终 models/qwen3.5-2b-hazard

已完成的阶段会自动跳过，中断后直接重跑同一命令即可续跑。
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import core as c

TRAIN_DIR = SRC / "train"
TEACHER_DIR = c.RUNS / "teacher_queries90"
EMBED_DIR = c.RUNS / "embed90_queries"
SFT_DIR = c.RUNS / "sft_B_teacher90"
GRPO_DIR = c.RUNS / "grpo90_sft_B"
LISTWISE_DIR = c.RUNS / "listwise90"
REPAIR_DIR = c.RUNS / "joint_repair"

EXTRA_FILES = ("chat_template.jinja", "video_preprocessor_config.json", "configuration.json")


def run_script(script, extra_args=()):
    cmd = [sys.executable, "-u", str(TRAIN_DIR / script), *map(str, extra_args)]
    print("\n>>> 运行：" + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=c.ROOT, check=True)


def copy_extras(base_dir, dest_dir):
    for name in EXTRA_FILES:
        src = base_dir / name
        dst = dest_dir / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)


def replace_dir(staging, target):
    backup = target.with_name(target.name + ".bak")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    try:
        staging.rename(target)
    except Exception:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def merge_embedder(lora_dir, output_dir):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLModel

    print(f"\n>>> 融合检索模型：{lora_dir} -> {output_dir}", flush=True)
    processor = AutoProcessor.from_pretrained(c.EMBED_MODEL, local_files_only=True)
    base = Qwen3VLModel.from_pretrained(
        c.EMBED_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda")
    merged = PeftModel.from_pretrained(base, str(lora_dir), is_trainable=False).merge_and_unload()
    staging = output_dir.with_name(output_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    merged.save_pretrained(staging, safe_serialization=True)
    processor.save_pretrained(staging)
    copy_extras(c.EMBED_MODEL, staging)
    replace_dir(staging, output_dir)
    del merged, base, processor
    c.release()


def merge_vlm(query_lora, rerank_lora, output_dir):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    print(f"\n>>> 融合生成与重排模型：{query_lora} + {rerank_lora} -> {output_dir}", flush=True)
    processor = AutoProcessor.from_pretrained(c.STUDENT_MODEL, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        c.STUDENT_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda")
    step1 = PeftModel.from_pretrained(base, str(query_lora), is_trainable=False).merge_and_unload()
    merged = PeftModel.from_pretrained(step1, str(rerank_lora), is_trainable=False).merge_and_unload()
    staging = output_dir.with_name(output_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    merged.save_pretrained(staging, safe_serialization=True)
    processor.save_pretrained(staging)
    copy_extras(c.STUDENT_MODEL, staging)
    replace_dir(staging, output_dir)
    del merged, step1, base, processor
    c.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-step", type=int, choices=range(1, 8), default=1, help="从第几步开始执行（1-7），默认 1")
    parser.add_argument("--embed-epochs", type=int, default=3, help="步骤 1 检索模型训练轮数，默认 3")
    parser.add_argument("--sft-epochs", type=float, default=1, help="步骤 3 SFT 训练轮数，默认 1")
    parser.add_argument("--listwise-epochs", type=int, default=2, help="步骤 5 Listwise 训练轮数，默认 2")
    parser.add_argument("--repair-steps", type=int, default=80, help="步骤 7 联合修复步数，默认 80")
    parser.add_argument("--bge-lora", type=str, default=None,
                        help="步骤 4 GRPO 用的 BGE LoRA 目录；不填时若默认路径存在则使用，否则使用未微调原版 BGE")
    parser.add_argument("--force", action="store_true", help="不跳过已有产物，强制重新运行所选步骤")
    args = parser.parse_args()

    embed_ckpt = EMBED_DIR / f"epoch-{args.embed_epochs}"
    sft_ckpt = SFT_DIR / "final"
    grpo_ckpt = GRPO_DIR / "final"
    merge_flag = c.RUNS / ".merged_before_repair"

    # 步骤 1：训练检索 LoRA
    if args.from_step <= 1:
        if (embed_ckpt / "adapter_model.safetensors").is_file() and not args.force:
            print(f"[1/7] 跳过检索训练，已有 {embed_ckpt}", flush=True)
        else:
            if not (TEACHER_DIR / "train.jsonl").is_file():
                raise SystemExit(f"缺少教师检索词文件：{TEACHER_DIR / 'train.jsonl'}")
            if args.force and EMBED_DIR.exists():
                shutil.rmtree(EMBED_DIR)
            run_script("train_embed.py", ("--output", EMBED_DIR, "--epochs", args.embed_epochs))

    # 步骤 2：统计教师检索词命中（产出 SFT 所需的 retrieval.jsonl）
    if args.from_step <= 2:
        if (TEACHER_DIR / "retrieval.jsonl").is_file() and not args.force:
            print(f"[2/7] 跳过教师命中统计，已有 {TEACHER_DIR / 'retrieval.jsonl'}", flush=True)
        else:
            run_script("teacher.py", ("--output", TEACHER_DIR, "--embedder", embed_ckpt))

    # 步骤 3：训练学生 SFT LoRA
    if args.from_step <= 3:
        if (sft_ckpt / "adapter_model.safetensors").is_file() and not args.force:
            print(f"[3/7] 跳过 SFT 训练，已有 {sft_ckpt}", flush=True)
        else:
            if args.force and SFT_DIR.exists():
                shutil.rmtree(SFT_DIR)
            run_script("train_sft.py", ("--output", SFT_DIR, "--epochs", args.sft_epochs))

    # 步骤 4：GRPO 强化学习
    if args.from_step <= 4:
        if (grpo_ckpt / "adapter_model.safetensors").is_file() and not args.force:
            print(f"[4/7] 跳过 GRPO 训练，已有 {grpo_ckpt}", flush=True)
        else:
            if args.bge_lora is not None:
                ranker = args.bge_lora
            elif (c.BGE_LORA / "adapter_model.safetensors").is_file():
                ranker = str(c.BGE_LORA)
            else:
                ranker = "none"
            if args.force and GRPO_DIR.exists():
                shutil.rmtree(GRPO_DIR)
            run_script("train_grpo.py", (
                "--sft", sft_ckpt,
                "--embedder", embed_ckpt,
                "--ranker", ranker,
                "--output", GRPO_DIR,
            ))

    # 步骤 5：Listwise 重排 LoRA（FLA 加速）
    if args.from_step <= 5:
        if (LISTWISE_DIR / "best.json").is_file() and not args.force:
            print(f"[5/7] 跳过 Listwise 训练，已有 {LISTWISE_DIR / 'best.json'}", flush=True)
        else:
            if args.force and LISTWISE_DIR.exists():
                shutil.rmtree(LISTWISE_DIR)
            run_script("listwise_fast.py", ("--epochs", args.listwise_epochs))

    # 步骤 6：融合检索模型 + 融合生成/重排模型
    if args.from_step <= 6:
        if merge_flag.is_file() and not args.force:
            print("[6/7] 跳过模型融合，已完成基础融合", flush=True)
        else:
            best = c.read_json(LISTWISE_DIR / "best.json")
            rerank_ckpt = Path(best["path"])
            merge_embedder(embed_ckpt, c.HAZARD_EMBEDDER)
            merge_vlm(grpo_ckpt, rerank_ckpt, c.HAZARD_MODEL)
            c.RUNS.mkdir(parents=True, exist_ok=True)
            merge_flag.write_text("ok\n", encoding="utf-8")

    # 步骤 7：融合后联合修复微调，并最终写回 models/qwen3.5-2b-hazard
    if args.from_step <= 7:
        if (REPAIR_DIR / "val_metrics.json").is_file() and not args.force:
            print(f"[7/7] 跳过联合修复，已有 {REPAIR_DIR / 'val_metrics.json'}", flush=True)
        else:
            run_script("train_joint_repair.py", ("--steps", args.repair_steps, "--output", c.HAZARD_MODEL))

    print("\n全部训练流程完成！", flush=True)
    print("  生成与重排模型：", c.HAZARD_MODEL)
    print("  向量检索模型：  ", c.HAZARD_EMBEDDER)


if __name__ == "__main__":
    main()
