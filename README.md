# 隐患图片法规检索与重排

输入现场隐患照片与隐患名称，输出最匹配的法规条款。

## 模型地址

两个融合后的部署模型已发布到 Hugging Face，可直接下载：

| 模型 | Hugging Face 地址 | 作用 |
| --- | --- | --- |
| `qwen3.5-2b-hazard` | https://huggingface.co/liushifu/qwen3.5-2b-hazard | 看图生成检索词，并对候选法规做重排 |
| `qwen3-vl-embedding-2b-hazard` | https://huggingface.co/liushifu/qwen3-vl-embedding-2b-hazard | 把检索词编码成向量，用于法规检索 |

```bash
huggingface-cli download liushifu/qwen3.5-2b-hazard --local-dir models/qwen3.5-2b-hazard
huggingface-cli download liushifu/qwen3-vl-embedding-2b-hazard --local-dir models/qwen3-vl-embedding-2b-hazard
```

## 环境

```bash
conda activate hazard-cu124
cd /root/liushifu/hazard
pip install -r requirements.txt
```

## 目录结构

```text
hazard/
├── src/
│   ├── train.py          # 一键运行完整训练与融合
│   ├── eval.py           # 测试集 / 验证集批量评估
│   ├── infer.py          # 单图端到端推理
│   ├── core/             # 路径配置、数据索引与模型封装
│   └── train/            # 各阶段训练子脚本
├── hazard_dataset/       # train(3650) / validation(100) / test(300) + regulations(23918 条法规索引)
├── models/               # 原始底座与融合后的部署模型
└── third_party/          # 本地自带的 faiss 与 fla
```

---

## 一、两个模型怎么用

部署与推理只需使用 `models/` 下的两个融合后的标准 HuggingFace 目录（直接 `from_pretrained` 加载，无需 PEFT / LoRA）。对应公开地址见上文「模型地址」。

| 模型目录 | Hugging Face 地址 | 基座 | 作用 |
| --- | --- | --- | --- |
| `models/qwen3.5-2b-hazard` | https://huggingface.co/liushifu/qwen3.5-2b-hazard | Qwen3.5-2B | ① 看图 + 隐患名称生成 3 条检索词；② 对候选法规做 Listwise 重排 |
| `models/qwen3-vl-embedding-2b-hazard` | https://huggingface.co/liushifu/qwen3-vl-embedding-2b-hazard | Qwen3-VL-Embedding-2B | ① 编码检索词查 FAISS 法规库；② 编码隐患名称匹配 Top3 历史案例 |

### 1. 命令行一键推理（推荐）

输入图片路径和隐患名称，自动跑完「生成 3 条检索词 → 向量检索 Top10 → 匹配 3 条历史案例 → 重排输出 Top5」：

```bash
python src/infer.py \
  --image hazard_dataset/test/images/3.jpg \
  --name 泵前压力表渗漏
```

可选参数：

- `--top 5`：输出前几条法规，默认 5（范围 1–34）
- `--output out.json`：把检索词、历史案例、候选池和重排结果另存为 JSON



## 二、评估测试集

评估两个融合模型在 300 张测试集（`hazard_dataset/test/annotations.jsonl`）上的端到端表现，输出：

- 有效检索词比例
- 仅检索词召回 Top1 / Top3 / Top5 / Top10
- 检索词 + 3 条历史案例合并召回 Top1 / Top3 / Top5 / Top10
- Listwise 重排 Top1 / Top3 / Top5

```bash
# 完整评估 300 张测试集
python src/eval.py

# 保存逐图明细与汇总到 JSON
python src/eval.py --output eval_test.json
```


---

## 三、训练命令

最终产出 `models/qwen3.5-2b-hazard` 和 `models/qwen3-vl-embedding-2b-hazard`：

```bash
python src/train.py
```

说明：

- 依赖底座模型 `models/qwen3.5-2b_model`、`models/Qwen3-VL-Embedding-2B`，训练数据 `hazard_dataset/train/annotations.jsonl`（3650 张），以及教师检索词 `runs/teacher_queries90/train.jsonl`。
- 已完成的阶段会自动跳过，中断后直接重跑 `python src/train.py` 即可续跑。
- 支持 `--from-step N`（1–7）从指定阶段开始，或 `--force` 强制重跑。
