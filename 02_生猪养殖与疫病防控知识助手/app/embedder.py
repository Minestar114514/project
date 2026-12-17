import zlib

import numpy as np
import onnxruntime as ort
import tokenizers

from app import config

session = None
tokenizer = None
dim = config.EMBED_DIM

if config.ONNX_MODEL_PATH.is_file() and config.TOKENIZER_PATH.is_file():
    try:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(
            str(config.ONNX_MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )
        tokenizer = tokenizers.Tokenizer.from_file(str(config.TOKENIZER_PATH))
        tokenizer.enable_truncation(max_length=config.MAX_SEQ_LEN)
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>", length=None)
        print("bge-m3 ONNX 已加载｜维度", dim)
    except Exception as exc:
        print("bge-m3 加载失败，改用字符哈希编码器：", exc)
        session = None
        tokenizer = None
else:
    print("未找到 bge-m3 权重，改用字符哈希编码器")


def l2_normalize(matrix):
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (array / norms).astype(np.float32)


def hash_embed(texts):
    rows = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        clean = (text or "").strip() or "空文本"
        for n in (1, 2, 3):
            for i in range(len(clean) - n + 1):
                slot = zlib.crc32(clean[i : i + n].encode("utf-8")) % dim
                rows[row, slot] += 1.0
    return l2_normalize(rows)


def encode(texts):
    if isinstance(texts, str):
        texts = [texts]
    cleaned = [(t or "").strip() or "空文本" for t in texts]
    if not cleaned:
        return np.zeros((0, dim), dtype=np.float32)
    if session is None:
        return hash_embed(cleaned)

    vectors = []
    for start in range(0, len(cleaned), config.EMBED_BATCH_SIZE):
        batch = cleaned[start : start + config.EMBED_BATCH_SIZE]
        encodings = tokenizer.encode_batch(batch)
        input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)
        outputs = session.run(
            ["dense_vecs"], {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        vectors.append(np.asarray(outputs[0], dtype=np.float32))
    return l2_normalize(np.vstack(vectors))


def encode_one(text):
    return encode([text])[0]
