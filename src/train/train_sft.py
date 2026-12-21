"""学生模型 SFT：Qwen3.5-2B 看图片和隐患名称，学习输出教师的 3 条检索词。

只用教师检索词至少一条命中 Top10 的训练图（3642 张）。LoRA 加在语言层，视觉投影层整层训练，视觉编码器冻结。

    python src/train/train_sft.py
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

from core import (RUNS, TRAIN_LABELS, answer_text, check, load_docs, load_labels, load_student, picture, read_jsonl,
                    save_student, strict_queries, student_text, wait_gpu)

TEACHER = RUNS / "teacher_queries90"


def training_rows():
    labels = {r["image_name"]: r for r in load_labels(TRAIN_LABELS, load_docs())}
    rows = []
    for r in read_jsonl(TEACHER / "retrieval.jsonl"):
        label = labels[r["image_name"]]
        check(r["clause_id"] == label["clause_id"], "教师检索记录和标注不一致：" + r["image_name"])
        check(strict_queries(answer_text(r["queries"])) == r["queries"], "检索词格式错误：" + r["image_name"])
        if any(r["ranks"]):
            rows.append(dict(image_name=r["image_name"], hazard_name=label["hazard_name"], queries=r["queries"]))
    return rows


def encode(processor, row):
    """标签只覆盖助手回答的 JSON 和结束符，图片和提示词部分不计损失。"""
    import torch
    user = [{"role": "user", "content": [{"type": "image", "image": picture(row["image_name"])},
                                         {"type": "text", "text": student_text(row["hazard_name"])}]}]
    answer = answer_text(row["queries"])
    options = dict(tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
    prefix = processor.apply_chat_template(user, add_generation_prompt=True, **options)["input_ids"][0]
    features = dict(processor.apply_chat_template(user + [{"role": "assistant", "content": answer}],
                                                  add_generation_prompt=False, **options))
    ids = features["input_ids"][0]
    tail = processor.tokenizer(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    check(ids[:len(prefix)].tolist() == prefix.tolist() and ids[len(prefix):].tolist() == tail,
          "训练文本和推理时的提示不一致")
    keep = len(tail) + 1
    labels = ids[-keep:].clone()
    labels[0] = -100
    labels[-1] = -100
    features["labels"] = labels[None]
    features["logits_to_keep"] = keep
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "sft_B_teacher90")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--limit", type=int, help="只取前 N 张，用于试跑")
    parser.add_argument("--steps", type=int, default=-1, help="最多训练多少步，用于试跑")
    args = parser.parse_args()
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    rows = training_rows()
    print(f"训练样本 {len(rows)}", flush=True)
    check(args.limit or len(rows) == 3642, f"预期 3642 张命中 Top10 的训练图，实际 {len(rows)}")
    rows = rows[:args.limit] if args.limit else rows
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(dict(
        rows=len(rows), epochs=args.epochs, steps=args.steps, batch_size=1, accumulation=16, learning_rate=1e-4,
        warmup_ratio=0.05, lora="r16 alpha32 dropout0.05 + visual.merger"), indent=2) + "\n")

    wait_gpu()
    processor, model = load_student(trainable=True)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    class SaveEpoch(TrainerCallback):
        def on_epoch_end(self, train_args, state, control, model=None, **kwargs):
            save_student(model, processor, args.output / f"epoch-{round(state.epoch)}")

    options = TrainingArguments(
        output_dir=str(args.output), per_device_train_batch_size=1, gradient_accumulation_steps=16,
        learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.05, num_train_epochs=args.epochs,
        max_steps=args.steps, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False, logging_steps=10,
        save_strategy="no", report_to=[], seed=42, data_seed=42, optim="adamw_torch")
    trainer = Trainer(model=model, args=options, train_dataset=rows,
                      data_collator=lambda batch: encode(processor, batch[0]), callbacks=[SaveEpoch()])
    trainer.train()
    save_student(model, processor, args.output / "final")
    torch.cuda.empty_cache()
    print("完成，权重在", args.output / "final", flush=True)


if __name__ == "__main__":
    main()
