"""项目路径与提示词配置。"""
import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")

DATASET = ROOT / "hazard_dataset"
DOCS = DATASET / "docs"
TRAIN_LABELS = DATASET / "train/annotations.jsonl"
TEST_LABELS = DATASET / "test/annotations.jsonl"
VAL_LABELS = DATASET / "validation/annotations.jsonl"
IMAGE_DIRS = [DATASET / split / "images" for split in ("train", "test", "validation")]
INDEX = DATASET / "regulations"
META = INDEX / "regulations_meta.jsonl"
FAISS_INDEX = INDEX / "regulations.faiss"
RUNS = ROOT / "runs"
MODELS = ROOT / "models"

STUDENT_MODEL = MODELS / "qwen3.5-2b_model"
EMBED_MODEL = MODELS / "Qwen3-VL-Embedding-2B"
HAZARD_MODEL = MODELS / "qwen3.5-2b-hazard"
HAZARD_EMBEDDER = MODELS / "qwen3-vl-embedding-2b-hazard"
RERANKER_MODEL = Path("/root/lsf/kb/model/embedding_model/bge-reranker-v2-m3")
BGE_LORA = RUNS / "bge90_rank5/model/epoch-1"
EMBED_INSTRUCTION = "Represent the user's input."

STUDENT_PROMPT = """你是工业安全生产法规检索专家。请根据输入的隐患现场图片，直接生成 3 条用于检索国家/行业安全法规的关键词查询，按以下三个维度构建：
1. 部件和可见异常
2. 所属设备的完好要求
3. 上位系统的通用检查要求

要求：去除虚词，每条查询仅保留空格分隔的核心关键词，视角互斥。仅输出合法 JSON，不要包含任何解释：
{
  "queries": [
    "查询1",
    "查询2",
    "查询3"
  ]
}"""
LORA_TARGETS = r"^model\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
PROJECTOR_SUFFIXES = tuple("visual.merger." + s for s in (
    "norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias"))
