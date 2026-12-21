"""核心公共模块：路径配置、数据索引与模型封装。"""
from core.config import (BGE_LORA, DATASET, EMBED_MODEL, HAZARD_EMBEDDER, HAZARD_MODEL, INDEX, LORA_TARGETS, MODELS,
                         ROOT, RUNS, STUDENT_MODEL, TEST_LABELS, THIRD_PARTY, TRAIN_LABELS, VAL_LABELS)
from core.data import (check, digest, doc_bank, load_docs, load_index, load_labels, picture, read_json, read_jsonl,
                       same_config, save_json, write_jsonl)
from core.models import (Encoder, answer_text, bge_scores, check_adapter, gpu_state, guard, kb_only, load_bge_ranker,
                         load_student, release, save_student, search, strict_queries, strip_fence, student_generate,
                         student_inputs, student_text, wait_gpu)
