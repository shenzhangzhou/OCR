# -*- coding: utf-8 -*-
"""
PP-OCRv6 速度基准测试 (onnxruntime / tensorrt 双后端).

用法:
    python benchmark.py                                   # ORT 后端 (兼容旧行为)
    python benchmark.py --backend trt                     # TensorRT 后端 (默认 fp16)
    python benchmark.py --backend trt --precision fp32    # TRT fp32 引擎
    python benchmark.py --compare                         # 双后端计时 + 正确性对比
    python benchmark.py --iter 50 --tier small --dir test_files

指标:
    - 每张图的平均端到端识别时间 (det + rec)
    - 每张图的平均检测时间
    - 每个文本块的平均识别时间 (rec, 按文本块数归一)

注: 正式性能数字建议分进程各跑一次 (避免 ORT 显存池与 TRT buffer
互相干扰); ``--compare`` 同进程仅供快速对照 + 正确性验证。
"""

import os
import time
import argparse
import statistics

import cv2
import numpy as np

# 默认测试图目录 (本仓库自带; 旧默认 PaddleOCR/tests/test_files 不存在)
DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_files")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder: str):
    folder = os.path.abspath(folder)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"测试目录不存在: {folder}")
    files = []
    for name in sorted(os.listdir(folder)):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMG_EXTS:
            files.append(os.path.join(folder, name))
    if not files:
        raise FileNotFoundError(f"目录中没有图片: {folder}")
    return files


def load_backend(backend: str, tier: str, precision: str, use_gpu: bool):
    """Lazy-import the selected backend module and build its OCR model.

    Both modules expose the identical ``OCR_Pure_V4`` / ``load_image`` /
    ``_get_rotate_crop_image`` / ``_order_boxes_clockwise`` surface, so the
    timing loop below is backend-agnostic.
    """
    if backend == "ort":
        import ppocrv6_onnx as mod

        model = mod.OCR_Pure_V4(
            use_gpu=use_gpu,
            is_efficiency_mode=(tier == "small"),
            v5_weights_mode=True,
        )
    elif backend == "trt":
        import ppocrv6_trt as mod

        model = mod.OCR_Pure_V4(
            is_efficiency_mode=(tier == "small"),
            precision=precision,
        )
    else:
        raise ValueError(f"unknown backend: {backend}")
    return model, mod


def run(model, img_paths, iterations, mod):
    """
    对给定图片列表跑 ``iterations`` 轮, 精确分阶段计时。

    直接调用底层 text_detector / text_recognizer, 以便单独测出 det 与 rec 的耗时。
    返回每张图的: e2e_times, det_times, rec_per_box_times, box_counts。
    """
    load_image = mod.load_image
    get_crop = mod._get_rotate_crop_image
    order_boxes = mod._order_boxes_clockwise

    # 预读图 (不计时), 避免磁盘 IO 干扰。
    imgs = [load_image(p) for p in img_paths]

    e2e_times = {p: [] for p in img_paths}
    det_times = {p: [] for p in img_paths}
    rec_total_times = {p: [] for p in img_paths}  # 单张图全部文本块的 rec 总耗时
    box_counts = {p: 0 for p in img_paths}

    # warm up: 先跑一轮, 触发引擎内部的图优化 / 内存分配 / 首次 shape 绑定。
    for img in imgs:
        boxes = model.text_detector(img)
        if boxes.shape[0] > 0:
            crops = [get_crop(img, b) for b in boxes]
            model.text_recognizer.recognize(crops)

    # 正式计时
    for it in range(iterations):
        for path, img in zip(img_paths, imgs):
            t0 = time.perf_counter()

            # ---- det ----
            t_det0 = time.perf_counter()
            boxes = model.text_detector(img)
            boxes = order_boxes(boxes)
            t_det = time.perf_counter() - t_det0

            n_boxes = int(boxes.shape[0])

            # ---- rec ----
            t_rec0 = time.perf_counter()
            if n_boxes > 0:
                crops = [get_crop(img, b) for b in boxes]
                model.text_recognizer.recognize(crops)
            t_rec = time.perf_counter() - t_rec0

            t_e2e = time.perf_counter() - t0

            det_times[path].append(t_det)
            rec_total_times[path].append(t_rec)
            e2e_times[path].append(t_e2e)
            box_counts[path] = n_boxes

    return e2e_times, det_times, rec_total_times, box_counts


def summarize(img_paths, mod, e2e, det, rec_total, boxes, label):
    """打印每图明细 + 汇总, 返回 (avg_e2e, avg_det, avg_rec_per_box, total_boxes)。"""
    load_image = mod.load_image

    header = f"{'图片':<28} {'尺寸':>11} {'块数':>4} | {'端到端':>12} {'检测':>12} {'识别/块':>12}"
    print(header)
    print("-" * len(header))

    all_e2e = []
    all_det = []
    all_rec_per_box = []
    total_boxes = 0

    for p in img_paths:
        name = os.path.basename(p)
        img = load_image(p)
        h, w = img.shape[:2]
        n_box = boxes[p]
        total_boxes += n_box

        e2e_mean = statistics.mean(e2e[p]) if e2e[p] else 0.0
        det_mean = statistics.mean(det[p]) if det[p] else 0.0
        rec_total_mean = statistics.mean(rec_total[p]) if rec_total[p] else 0.0
        rec_per_box = rec_total_mean / n_box if n_box > 0 else 0.0

        all_e2e.append(e2e_mean)
        all_det.append(det_mean)
        if n_box > 0:
            all_rec_per_box.append(rec_total_mean / n_box)

        print(f"{name:<28} {w}x{h:>4} {n_box:>4} | "
              f"{fmt_ms(e2e_mean):>12} {fmt_ms(det_mean):>12} {fmt_ms(rec_per_box):>12}")

    avg_e2e = statistics.mean(all_e2e) if all_e2e else 0
    avg_det = statistics.mean(all_det) if all_det else 0
    avg_rec_per_box = statistics.mean(all_rec_per_box) if all_rec_per_box else 0

    print("=" * 72)
    print(f"汇总 [{label}] (所有图片平均)")
    print("=" * 72)
    print(f"  每张图平均端到端时间 : {fmt_ms(avg_e2e)}")
    print(f"  每张图平均检测时间   : {fmt_ms(avg_det)}")
    print(f"  每文本块平均识别时间 : {fmt_ms(avg_rec_per_box)}")
    print(f"  总文本块数           : {total_boxes}")

    print(f"AVG_E2E[{label}]={avg_e2e*1000:.2f}ms  AVG_DET[{label}]={avg_det*1000:.2f}ms  "
          f"AVG_REC_PER_BOX[{label}]={avg_rec_per_box*1000:.2f}ms")

    fps = 1.0 / avg_e2e if avg_e2e > 0 else 0
    print(f"估算吞吐 (端到端)     : {fps:.2f} 张/秒")
    return avg_e2e, avg_det, avg_rec_per_box, total_boxes


def compare_correctness(img_paths, ort_model, trt_model, atol_conf=0.02):
    """逐图对比双后端 ocr() 结果: 文本集合 / box 数 / 匹配文本的 |Δavg_conf|。"""
    print("=" * 72)
    print("正确性对比 (ORT vs TRT)")
    print("=" * 72)
    n_pass = 0
    for p in img_paths:
        t1, r1 = ort_model.ocr(p, det=True, rec=True, cls=False)
        t2, r2 = trt_model.ocr(p, det=True, rec=True, cls=False)
        texts_ort = sorted(t1)
        texts_trt = sorted(t2)
        same_texts = texts_ort == texts_trt
        same_nbox = len(r1) == len(r2)
        # conf delta over matched texts (sorted pairing)
        conf_delta = 0.0
        if same_texts and t1:
            c1 = sorted((it["score"][1] for it in r1 if it.get("score")), reverse=True)
            c2 = sorted((it["score"][1] for it in r2 if it.get("score")), reverse=True)
            if c1 and c2 and len(c1) == len(c2):
                conf_delta = max(abs(a - b) for a, b in zip(c1, c2))
        ok = same_texts and same_nbox
        n_pass += int(ok)
        status = "PASS" if ok else "FAIL"
        name = os.path.basename(p)
        if ok:
            print(f"  [{status}] {name:<28} boxes={len(r1):>2} max|Δconf|={conf_delta:.4f}")
        else:
            only_ort = [t for t in texts_ort if t not in texts_trt]
            only_trt = [t for t in texts_trt if t not in texts_ort]
            print(f"  [{status}] {name:<28} boxes ort={len(r1)} trt={len(r2)}")
            if only_ort:
                print(f"         仅 ORT 识别出: {only_ort[:5]}")
            if only_trt:
                print(f"         仅 TRT 识别出: {only_trt[:5]}")
    print("-" * 72)
    print(f"一致率: {n_pass}/{len(img_paths)}")
    return n_pass, len(img_paths)


def fmt_ms(seconds):
    """秒 -> 毫秒字符串, 保留 2 位小数。"""
    return f"{seconds * 1000:.2f} ms"


def main():
    parser = argparse.ArgumentParser(description="PP-OCRv6 速度基准测试 (ORT / TRT)")
    parser.add_argument("--dir", default=DEFAULT_DIR, help=f"测试图片目录 (默认 {DEFAULT_DIR})")
    parser.add_argument("--iter", type=int, default=100, help="整个文件夹跑多少轮 (默认 100)")
    parser.add_argument("--tier", choices=["small", "medium"], default="medium", help="模型等级 (默认 medium)")
    parser.add_argument("--backend", choices=["ort", "trt"], default="ort",
                        help="推理后端 (默认 ort, 兼容旧行为)")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                        help="TRT 引擎精度 (仅 --backend trt / --compare 生效, 默认 fp16)")
    parser.add_argument("--compare", action="store_true",
                        help="双后端计时 + 正确性对比 (正式性能数字建议分进程各跑)")
    parser.add_argument("--gpu", action="store_true", help="ORT 后端使用 GPU (CUDA); TRT 恒为 GPU")
    args = parser.parse_args()

    img_paths = list_images(args.dir)
    print("=" * 72)
    print("PP-OCRv6 速度基准测试")
    print("=" * 72)
    print(f"后端        : {args.backend.upper() if not args.compare else 'ORT + TRT (--compare)'}")
    if args.backend == "trt" or args.compare:
        print(f"TRT 精度   : {args.precision}")
    print(f"模型等级    : {args.tier}")
    print(f"执行设备    : {'GPU' if (args.gpu or args.backend == 'trt' or args.compare) else 'CPU'}")
    print(f"迭代轮数    : {args.iter}")
    print(f"图片数量    : {len(img_paths)}")
    print(f"图片目录    : {os.path.dirname(img_paths[0])}")

    if args.compare:
        print("-" * 72)
        print("加载 ORT 模型 ...")
        ort_model, om = load_backend("ort", args.tier, args.precision, use_gpu=True)
        print("加载 TRT 模型 ...")
        trt_model, tm = load_backend("trt", args.tier, args.precision, use_gpu=True)
        print("开始测试 ...\n")

        print(">>> ORT 后端 <<<")
        e2e, det, rec_total, boxes = run(ort_model, img_paths, args.iter, om)
        ort_stats = summarize(img_paths, om, e2e, det, rec_total, boxes, "ORT")
        print()
        print(">>> TRT 后端 <<<")
        e2e, det, rec_total, boxes = run(trt_model, img_paths, args.iter, tm)
        trt_stats = summarize(img_paths, tm, e2e, det, rec_total, boxes, f"TRT-{args.precision}")
        print()

        if trt_stats[0] > 0 and ort_stats[0] > 0:
            sp = ort_stats[0] / trt_stats[0]
            print(f"端到端加速比 (ORT / TRT): {sp:.2f}x")
            print(f"  det 加速比: {ort_stats[1] / trt_stats[1]:.2f}x" if trt_stats[1] > 0 else "")
            print(f"  rec/块加速比: {ort_stats[2] / trt_stats[2]:.2f}x" if trt_stats[2] > 0 else "")
            print("=" * 72)

        n_pass, n_total = compare_correctness(img_paths, ort_model, trt_model)
        if n_pass < n_total:
            raise SystemExit(1)
        return

    print("-" * 72)
    print("加载模型 ...")
    model, mod = load_backend(args.backend, args.tier, args.precision, use_gpu=args.gpu)
    print("模型加载完成, 开始测试 ...\n")

    e2e, det, rec_total, boxes = run(model, img_paths, args.iter, mod)
    summarize(img_paths, mod, e2e, det, rec_total, boxes,
              f"{args.backend.upper()}" + (f"-{args.precision}" if args.backend == "trt" else ""))
    print("=" * 72)


if __name__ == "__main__":
    main()
