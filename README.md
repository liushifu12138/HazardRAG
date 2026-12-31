# 隐患图片法规检索与重排

输入现场隐患照片和隐患名称，从法规库中找出最匹配的条款。

整个流程是：

1. 把法规文档切成条款片段
2. 用检索模型把片段编成向量，写入 FAISS
3. 看图生成检索词，检索候选条款
4. 如有历史案例，再补充相似案例
5. 对候选条款重排，输出最相关结果

## 环境

```bash
conda activate hazard-cu124
pip install -r requirements.txt
```

如果希望重排更快，可额外安装：

```bash
pip install flash-linear-attention einops
```


## 下载模型

把两个融合模型下载到 `models/`：

| 本地目录 | 地址 | 作用 |
| --- | --- | --- |
| `models/qwen3.5-2b-hazard` | https://huggingface.co/liushifu/qwen3.5-2b-hazard | 看图生成检索词，并对候选条款重排 |
| `models/qwen3-vl-embedding-2b-hazard` | https://huggingface.co/liushifu/qwen3-vl-embedding-2b-hazard | 把文本编成向量，用于法规检索和历史案例匹配 |

```bash
huggingface-cli download liushifu/qwen3.5-2b-hazard --local-dir models/qwen3.5-2b-hazard
huggingface-cli download liushifu/qwen3-vl-embedding-2b-hazard --local-dir models/qwen3-vl-embedding-2b-hazard
```

如果要自己训练，还需要底座模型：

- `models/qwen3.5-2b_model`
- `models/Qwen3-VL-Embedding-2B`

## 目录结构

```text
HazardRAG/
├── src/
│   ├── prepare.py        # 一键完成切片和向量入库
│   ├── chunk_docs.py     # 只做文档切片
│   ├── build_index.py    # 只做向量入库
│   ├── infer.py          # 单张图片推理
│   ├── eval.py           # 测试集 / 验证集评估
│   ├── train.py          # 训练并融合两个模型
│   ├── core/             # 路径、数据读写、模型封装
│   └── train/            # 各阶段训练脚本
├── examples/docs/        # 示例法规，可用来先跑通切片
├── hazard_dataset/       # 你的数据，不入库
│   ├── docs/             # 原始法规文档
│   ├── regulations/      # 切片结果和 FAISS 索引
│   ├── train/            # 训练集图片和标注
│   ├── validation/       # 验证集
│   └── test/             # 测试集
├── models/               # 本地模型，不入库
└── runs/                 # 训练和推理缓存，不入库
```

`hazard_dataset/`、`models/`、`runs/` 含业务数据或大文件，不要提交到 Git。

## 用自己的数据跑

### 1. 放入法规文档

把法规文件放到 `hazard_dataset/docs/`。支持 `.txt`、`.md`、`.pdf`、`.docx`。

```bash
mkdir -p hazard_dataset/docs
cp /path/to/your/regulations/* hazard_dataset/docs/
```

想先试流程，可以直接用仓库里的示例：

```bash
mkdir -p hazard_dataset/docs
cp examples/docs/*.md hazard_dataset/docs/
```

### 2. 文档切片 + 向量入库

```bash
python src/prepare.py
```

它会依次做两件事：

1. 切片：按章节、条款标题把文档切开，写出  
   `hazard_dataset/regulations/regulations_meta.jsonl`
2. 入库：用 `models/qwen3-vl-embedding-2b-hazard` 编码每条切片，写出  
   `hazard_dataset/regulations/regulations.faiss`

也可以分开执行：

```bash
python src/chunk_docs.py
python src/build_index.py
```

切片文件每行类似：

```json
{"id": 2, "filename": "示例设备完好要求.md", "chunk_index": 1, "chunk_text": "示例设备完好要求\n### 1.2 密封\n压力表接头、阀门连接处应严密，无渗漏、无油污。"}
```

后面标注里的 `clause_id` 必须对应这里的 `id`，`clause_text` 必须和 `chunk_text` 完全一致。

如果只改了向量模型、切片没变，可以跳过切片：

```bash
python src/prepare.py --skip-chunk
```

### 3. 准备图片和标注

推理至少需要：

- 一张隐患照片
- 对应的隐患名称
- 已经建好的法规切片和向量库

如果还希望匹配历史案例，再准备训练集：

```text
hazard_dataset/train/images/1.jpg
hazard_dataset/train/annotations.jsonl
```

`annotations.jsonl` 每行一条，至少包含：

```json
{
  "image": "images/1.jpg",
  "image_name": "1.jpg",
  "hazard_name": "压力表接头渗漏",
  "clause_id": 2,
  "clause_text": "示例设备完好要求\n### 1.2 密封\n压力表接头、阀门连接处应严密，无渗漏、无油污。",
  "group_id": "G0001"
}
```

说明：

- `clause_id` 对应切片文件里的 `id`
- `clause_text` 必须和该切片的 `chunk_text` 一致
- `group_id` 用来避免把同一组图片当成历史案例；没有分组时可以写成图片名
- 没有训练集时，系统会跳过历史案例，只做检索和重排

评估还需要：

```text
hazard_dataset/validation/images/
hazard_dataset/validation/annotations.jsonl
hazard_dataset/test/images/
hazard_dataset/test/annotations.jsonl
```

### 4. 单张图片推理

```bash
python src/infer.py \
  --image hazard_dataset/test/images/1.jpg \
  --name 压力表接头渗漏
```

可选参数：

- `--top 5`：输出前几条，默认 5
- `--output out.json`：把检索词、历史案例和重排结果另存为 JSON

### 5. 评估自己的测试集

```bash
python src/eval.py
python src/eval.py --split validation
python src/eval.py --output eval_test.json
```

## 训练

如果要用自己的数据重新训练两个模型：

```bash
python src/train.py
```

训练前需要准备：

- 底座模型 `models/qwen3.5-2b_model`、`models/Qwen3-VL-Embedding-2B`
- 已切片并入库的法规库
- `hazard_dataset/train/annotations.jsonl`
- 教师检索词 `runs/teacher_queries90/train.jsonl`

训练过程写在 `runs/`，最终模型写回：

- `models/qwen3.5-2b-hazard`
- `models/qwen3-vl-embedding-2b-hazard`

已完成的阶段会自动跳过。中断后重新执行 `python src/train.py` 即可续跑。也可以用 `--from-step N` 从指定阶段开始，或用 `--force` 强制重跑。
