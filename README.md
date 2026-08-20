# PP-OCRv6 推理（ONNX Runtime / TensorRT）

PP-OCRv6（检测 + 识别）的纯 OpenCV/NumPy 推理实现。同一套预处理/后处理，双后端可切换：

- **`ppocrv6_onnx.py`** — ONNX Runtime 后端（CPU / GPU）
- **`ppocrv6_trt.py`** — TensorRT 后端（GPU，fp16/fp32，引擎缺失时自动从本地 ONNX 构建并缓存）

## 文件

| 文件 | 说明 |
|---|---|
| `ppocrv6_onnx.py` | ORT 推理（含自测 `python ppocrv6_onnx.py`） |
| `ppocrv6_trt.py` | TensorRT 推理（含自测 `python ppocrv6_trt.py`） |
| `convert_onnx_to_trt.py` | ONNX → TRT 引擎转换 CLI（构建 + 校验 + 缓存复用） |
| `benchmark.py` | 端到端基准（`--backend ort/trt`） |
| `profile_stages.py` | 分阶段耗时剖析（det/rec 各阶段毫秒级拆解） |
| `models/` | 模型目录（不入库；仅 `ppocrv6_dict.txt` 字典入库） |
| `test_files/` | 测试图片（9 张，基准默认目录） |

## 快速开始

```bash
# 1) 放置官方 ONNX 模型（PaddlePaddle PP-OCRv6 *_onnx 仓库的 inference.onnx）：
#    models/PP-OCRv6_{small,medium}_{det,rec}_onnx/inference.onnx
#    识别字典 models/ppocrv6_dict.txt 已入库。

# 2) ONNX Runtime 推理
python benchmark.py --backend ort --gpu --tier medium --dir test_files

# 3) TensorRT：显式转换（也可跳过，首次推理自动构建）
python convert_onnx_to_trt.py --tier all --precision fp16
python benchmark.py --backend trt --precision fp16 --tier medium --dir test_files
```

代码调用（两后端接口一致）：

```python
from ppocrv6_trt import OCR_Pure_V4            # 或 from ppocrv6_onnx import OCR_Pure_V4

model = OCR_Pure_V4(is_efficiency_mode=False, precision="fp16")
# is_efficiency_mode=False -> medium（默认，最高精度）; True -> small（轻量）
texts, results = model.ocr("test_files/book.jpg")   # texts: List[str]; results: box/text/score
```

## 性能（RTX PRO 6000 Blackwell，9 张测试图均值，20 轮）

| 后端 | 端到端 | 检测 | 识别/文本块 | 吞吐 |
|---|---|---|---|---|
| ORT-GPU medium | 329.3 ms | 76.0 ms | 9.45 ms | 3.0 张/s |
| **TRT medium FP16** | **129.6 ms** | 41.7 ms | 2.37 ms | **7.7 张/s** |
| TRT small FP16 | 135.6 ms | 36.3 ms | 2.03 ms | 7.4 张/s |

TRT FP16 较 ORT-GPU 端到端 **~2.5×**。精度：与 ORT 相比文本匹配 FP32 97.2% / FP16 94.7%，残差为跨引擎 kernel 数值差异（集中于低质量裁剪块）。

## 依赖

- Python ≥ 3.10，`opencv-python`、`numpy`、`onnxruntime-gpu`
- TensorRT 后端另需：`tensorrt-cu13 ≥ 10.13`（Blackwell sm_120）、`cuda-python`
