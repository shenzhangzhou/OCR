# -*- coding: utf-8 -*-
"""Stage-by-stage e2e profile: ORT vs TRT pipelines.

Decomposes per-image time into det_pre / det_infer / det_post / crop /
rec_pre / rec_infer / rec_post, mirroring ``OCR_Pure_V4._full_ocr``
exactly (det -> order -> crop -> batched recognize).

The two backends differ only in how inference is invoked
(``session.run`` vs ``engine.infer``); ``infer_of()`` hides that.
"""
import time
import glob
import numpy as np

from ppocrv6_onnx import OCR_Pure_V4 as OrtOCR, _get_rotate_crop_image, _order_boxes_clockwise, load_image
from ppocrv6_trt import OCR_Pure_V4 as TrtOCR


def infer_of(dev):
    """Return a callable(img_chw) -> preds for a det/rec device."""
    if hasattr(dev, "engine"):  # TRT
        return dev.engine.infer
    name = dev.input_name  # ORT
    return lambda chw: dev.session.run(None, {name: chw})[0]


def profile(model, tag, iters=10):
    imgs = [load_image(p) for p in sorted(glob.glob("test_files/*"))]
    det, rec = model.text_detector, model.text_recognizer
    det_infer, rec_infer_fn = infer_of(det), infer_of(rec)
    keys = ["det_pre", "det_infer", "det_post", "crop", "rec_pre", "rec_infer", "rec_post"]
    T = {k: 0.0 for k in keys}

    # warmup (context alloc, cudnn autotune, ...)
    for im in imgs:
        b = det(im)
        if len(b):
            rec.recognize([_get_rotate_crop_image(im, x) for x in b])

    for _ in range(iters):
        for im in imgs:
            t0 = time.perf_counter()
            chw, ratio = det.preprocess(im)
            t1 = time.perf_counter()
            pred = det_infer(chw)
            t2 = time.perf_counter()
            boxes = det.postprocess(pred, ratio_h=ratio, ratio_w=ratio)
            t3 = time.perf_counter()
            boxes = _order_boxes_clockwise(boxes)
            crops = [_get_rotate_crop_image(im, b) for b in boxes]
            t4 = time.perf_counter()
            tp = ti = td = 0.0
            for i in range(0, len(crops), rec.batch_num):
                cb = crops[i:i + rec.batch_num]
                ta = time.perf_counter()
                batch, _ratios = rec._preprocess_batch(cb)
                tb = time.perf_counter()
                out = rec_infer_fn(batch)
                tc = time.perf_counter()
                rec.decoder(out)
                td2 = time.perf_counter()
                tp += tb - ta
                ti += tc - tb
                td += td2 - tc
            T["det_pre"] += t1 - t0
            T["det_infer"] += t2 - t1
            T["det_post"] += t3 - t2
            T["crop"] += t4 - t3
            T["rec_pre"] += tp
            T["rec_infer"] += ti
            T["rec_post"] += td

    n = iters * len(imgs)
    tot = sum(T.values())
    print(f"{tag:10s} " + "  ".join(f"{k}={v / n * 1000:6.2f}" for k, v in T.items())
          + f"  TOTAL={tot / n * 1000:7.2f}ms")


if __name__ == "__main__":
    import sys
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    ort = OrtOCR(use_gpu=True, is_efficiency_mode=True)
    profile(ort, "ORT", iters)
    del ort
    trt = TrtOCR(is_efficiency_mode=True, precision="fp16")
    profile(trt, "TRT-fp16", iters)
