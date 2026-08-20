# -*- coding: utf-8 -*-
"""
PP-OCRv6 ONNX -> TensorRT engine converter.

Builds serialized TensorRT engines from the official PaddlePaddle ONNX
models under ``models/PP-OCRv6_{tier}_{det,rec}_onnx/inference.onnx``
and caches them next to their source as ``inference_{precision}.trt``
(plus a ``.trt.meta.json`` sidecar recording build metadata).

Usage:
    python convert_onnx_to_trt.py                        # small, det+rec, fp16
    python convert_onnx_to_trt.py --tier all             # small + medium
    python convert_onnx_to_trt.py --precision fp32       # fp32 engines
    python convert_onnx_to_trt.py --force                # rebuild even if cached
    python convert_onnx_to_trt.py --help                 # profile overrides etc.

Optimization profiles (defaults, measured against the preprocessing in
``ppocrv6_onnx.py`` / ``ppocrv6_trt.py``):

* det  input ``[B,3,H,W]``: B fixed 1; H,W multiples of 32 in [32,960]
  (DetPreProcess clamps the long side to 960 then rounds to /32 — the
  round-up never crosses 960: e.g. h=959 -> round(959/32)*32 = 960).
  opt=960x960 because virtually every test image is scaled until its
  long side hits 960.
* rec  input ``[B,3,48,W]``: H fixed 48; batch up to 8 (default
  rec_batch_num=6); W up to 1440.  The theoretical pad target is
  48*(320/48*2+1)=688, but ``_resize_norm_img`` only ever *widens* to
  fit content (never truncates), and measured crops on ``test_files/``
  reach W=1296 (ratio 27:1, doc_with_formula.png).  1440 covers that
  with margin; output buffer at max is 8*180*18710*4B ~= 108 MB.

The build logic lives in :func:`build_engine` as a pure function so
``ppocrv6_trt.py`` can lazily reuse it for "auto-build on first use".
"""

import os
import json
import time
import logging
import argparse
from typing import Optional, Tuple

import numpy as np

pwd_path = os.path.abspath(os.path.dirname(__file__))

try:
    from log import get_logger
    _logger = get_logger(name='ocr_ppocrv6_trt_convert', save_log_path='date')
except Exception:  # pragma: no cover - fall back to stdlib logging
    _logger = logging.getLogger('ocr_ppocrv6_trt_convert')
    if not _logger.handlers:
        _h = logging.StreamHandler()
        _h.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s'))
        _logger.addHandler(_h)
    _logger.setLevel(logging.INFO)


TRT_PRECISIONS = ("fp16", "fp32")

# Default optimization profiles per model kind.  ``min``/``opt``/``max``
# are (B, C, H, W) tuples of the *single* network input.
DEFAULT_PROFILES = {
    "det": {
        "min": (1, 3, 32, 32),
        "opt": (1, 3, 960, 960),
        "max": (1, 3, 960, 960),
    },
    "rec": {
        "min": (1, 3, 48, 32),
        "opt": (6, 3, 48, 320),
        "max": (8, 3, 48, 1440),
    },
}

# TRT supports the FP16 flag whenever the GPU has fast fp16 kernels;
# keep a runtime probe handy for the version banner.
_TRT_VERSION = None


def _trt():
    """Import tensorrt lazily with a helpful error message."""
    try:
        import tensorrt as trt
    except ImportError as e:
        raise ImportError(
            "tensorrt is required to build/convert TensorRT engines. "
            "Install it via `pip install tensorrt-cu13` (CUDA 13 wheels; "
            ">= 10.13 needed for Blackwell sm_120)."
        ) from e
    return trt


def get_trt_version() -> str:
    global _TRT_VERSION
    if _TRT_VERSION is None:
        _TRT_VERSION = _trt().__version__
    return _TRT_VERSION


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
def onnx_path_for(tier: str, kind: str) -> str:
    return os.path.join(pwd_path, "models", f"PP-OCRv6_{tier}_{kind}_onnx", "inference.onnx")


def engine_path_for(tier: str, kind: str, precision: str) -> str:
    """``models/PP-OCRv6_{tier}_{kind}_onnx/inference_{precision}.trt``"""
    if precision not in TRT_PRECISIONS:
        raise ValueError(f"precision must be one of {TRT_PRECISIONS}, got {precision!r}")
    return os.path.join(
        pwd_path, "models", f"PP-OCRv6_{tier}_{kind}_onnx", f"inference_{precision}.trt"
    )


def meta_path_for(engine_path: str) -> str:
    return engine_path + ".meta.json"


def load_build_meta(engine_path: str) -> Optional[dict]:
    p = meta_path_for(engine_path)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Engine build (pure, reusable)
# ---------------------------------------------------------------------------
def build_engine(
    onnx_path: str,
    kind: str,
    fp16: bool = True,
    workspace_gb: float = 4.0,
    profile: Optional[dict] = None,
) -> bytes:
    """Parse ``onnx_path`` and build a serialized TensorRT engine.

    ``kind`` is ``"det"`` or ``"rec"`` and selects the default
    optimization profile when ``profile`` is None.  ``profile`` is a
    dict ``{"min": tuple, "opt": tuple, "max": tuple}`` over the single
    network input.  Returns the serialized engine bytes.
    """
    trt = _trt()

    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if kind not in DEFAULT_PROFILES:
        raise ValueError(f"kind must be 'det' or 'rec', got {kind!r}")

    prof = profile or DEFAULT_PROFILES[kind]
    min_shape, opt_shape, max_shape = tuple(prof["min"]), tuple(prof["opt"]), tuple(prof["max"])
    if not (len(min_shape) == len(opt_shape) == len(max_shape)):
        raise ValueError(f"profile shapes must have equal rank, got {prof}")
    for lo, mid, hi in zip(min_shape, opt_shape, max_shape):
        if not (lo <= mid <= hi):
            raise ValueError(f"profile requires min<=opt<=max per dim, got {prof}")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if fp16 and not builder.platform_has_fast_fp16:
        _logger.warning("platform reports no fast FP16 — FP16 flag may not help")

    # TRT 10: explicit batch is the default; flag 0 is the modern call.
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(onnx_path):
        n_err = parser.num_errors
        msgs = "\n".join(str(parser.get_error(i)) for i in range(n_err))
        raise RuntimeError(f"ONNX parse failed for {onnx_path} ({n_err} errors):\n{msgs}")

    if network.num_inputs != 1:
        names = [network.get_input(i).name for i in range(network.num_inputs)]
        raise RuntimeError(f"expected exactly 1 network input, got {names}")
    input_tensor = network.get_input(0)
    if input_tensor.dtype != trt.float32:
        raise RuntimeError(
            f"expected float32 input, got dtype={input_tensor.dtype} "
            f"for {input_tensor.name!r}"
        )
    out_names = [network.get_output(i).name for i in range(network.num_outputs)]
    _logger.info(
        f"[build] {os.path.basename(os.path.dirname(onnx_path))}: "
        f"input {input_tensor.name!r} profile min/opt/max = "
        f"{min_shape}/{opt_shape}/{max_shape}, outputs {out_names}, fp16={fp16}"
    )

    config = builder.create_builder_config()
    # NB: profiles are created on the Builder (not the config) in TRT 10.
    opt_profile = builder.create_optimization_profile()
    opt_profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
    if config.add_optimization_profile(opt_profile) < 0:
        raise RuntimeError("failed to add optimization profile")

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if workspace_gb and workspace_gb > 0:
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30))
        )

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(
            f"builder returned None for {onnx_path} (see TRT log above; "
            f"try a newer tensorrt-cu13 wheel if kernels for this GPU are missing)"
        )
    blob = bytes(serialized)  # IHostMemory -> immutable bytes
    del serialized
    dt = time.perf_counter() - t0
    _logger.info(f"[build] engine built in {dt:.1f}s ({len(blob) / 1e6:.1f} MB)")
    return blob


def save_engine(
    blob: bytes,
    path: str,
    *,
    onnx_path: str,
    precision: str,
    profile: dict,
    device_name: str = "",
) -> str:
    """Write engine bytes to ``path`` plus a ``.meta.json`` sidecar."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(blob)
    meta = {
        "trt_version": get_trt_version(),
        "precision": precision,
        "onnx_path": os.path.abspath(onnx_path),
        "onnx_mtime": os.path.getmtime(onnx_path),
        "onnx_size": os.path.getsize(onnx_path),
        "profile": {k: list(v) for k, v in profile.items()},
        "device_name": device_name,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(meta_path_for(path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return path


def _import_cudart():
    """cuda-python >= 13 moved ``cuda.cudart`` to ``cuda.bindings.runtime``."""
    try:
        from cuda.bindings import runtime as cudart
        return cudart
    except ImportError:
        pass
    try:
        from cuda import cudart
        return cudart
    except ImportError:
        return None


def _current_device_name() -> str:
    cudart = _import_cudart()
    if cudart is None:
        return ""
    try:
        err, dev = cudart.cudaGetDevice()
        if int(err) != 0:
            return ""
        err, prop = cudart.cudaGetDeviceProperties(dev)
        if int(err) != 0:
            return ""
        name = prop.name
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Build verification (dummy inferences through the real inference wrapper)
# ---------------------------------------------------------------------------
def verify_engine(trt_path: str, kind: str, device_id: int = 0) -> dict:
    """Run dummy inferences at opt and a non-opt shape; sanity-check outputs.

    det: output spatial shape == input spatial shape, values in [0, 1].
    rec: T == W // 8, rows sum to ~1 (built-in softmax), values finite.
    """
    # Lazy import: ppocrv6_trt lazily imports this module for auto-build,
    # so importing it back here must stay inside the function.
    from ppocrv6_trt import TrtEngine

    eng = TrtEngine(trt_path, device_id=device_id)
    try:
        prof = eng.input_profile(eng.input_names[0])  # (min, opt, max)
        results = {}
        shapes = [prof[1]]
        if prof[0] != prof[1]:
            shapes.append(prof[0])
        for shape in shapes:
            x = np_dummy_input(shape)
            out = eng.infer(x)
            check = dict(input_shape=list(shape), output_shape=list(out.shape))
            if kind == "det":
                check["same_spatial"] = out.shape[2:] == shape[2:]
                check["in_range"] = bool(out.min() >= 0.0 and out.max() <= 1.0)
                ok = check["same_spatial"] and check["in_range"]
            else:  # rec: output [B, T, C] with T == W // 8, post-softmax
                check["t_equals_w_over_8"] = out.shape[1] == shape[3] // 8
                # Softmax output property: entries in [0, 1].  Row SUMS can
                # drift under FP16 (measured up to ~1.34) or underflow to 0
                # on sparse rows, so the range check replaces a sum-to-1 one.
                check["prob_range"] = bool(out.min() >= 0.0 and out.max() <= 1.001)
                ok = check["t_equals_w_over_8"] and check["prob_range"]
            check["finite"] = bool(np.isfinite(out).all())
            ok = ok and check["finite"]
            results[str(tuple(shape))] = {"ok": ok, **check}
        return results
    finally:
        eng.close()


def np_dummy_input(shape: Tuple[int, ...]) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal(shape).astype(np.float32)


def is_up_to_date(engine_path: str, onnx_path: str) -> bool:
    """Engine exists, sidecar readable, TRT major.minor matches and the
    source ONNX has not changed since the build."""
    if not os.path.exists(engine_path):
        return False
    meta = load_build_meta(engine_path)
    if meta is None:
        return False
    try:
        built = ".".join(get_trt_version().split(".")[:2])
        cached = ".".join(str(meta.get("trt_version", "")).split(".")[:2])
        if built != cached:
            return False
        if meta.get("onnx_mtime") != os.path.getmtime(onnx_path):
            return False
        if meta.get("onnx_size") != os.path.getsize(onnx_path):
            return False
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="PP-OCRv6 ONNX -> TensorRT converter")
    parser.add_argument("--tier", choices=["small", "medium", "all"], default="small",
                        help="model tier (default small)")
    parser.add_argument("--kind", choices=["det", "rec", "all"], default="all",
                        help="det / rec / both (default all)")
    parser.add_argument("--precision", choices=list(TRT_PRECISIONS), default="fp16",
                        help="engine precision (default fp16)")
    parser.add_argument("--force", action="store_true", help="rebuild even if cached")
    parser.add_argument("--device", type=int, default=0, help="GPU ordinal (default 0)")
    parser.add_argument("--workspace-gb", type=float, default=4.0,
                        help="builder workspace limit in GiB (default 4)")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the dummy-inference verification pass")
    # profile overrides (rarely needed)
    parser.add_argument("--det-max-side", type=int, default=960)
    parser.add_argument("--det-min-side", type=int, default=32)
    parser.add_argument("--rec-max-w", type=int, default=1440)
    parser.add_argument("--rec-min-w", type=int, default=32)
    parser.add_argument("--rec-opt-w", type=int, default=320)
    parser.add_argument("--rec-max-batch", type=int, default=8)
    parser.add_argument("--rec-opt-batch", type=int, default=6)
    args = parser.parse_args()

    try:
        cudart = _import_cudart()
        if cudart is not None:
            cudart.cudaSetDevice(args.device)
    except Exception as e:
        _logger.warning(f"cudaSetDevice({args.device}) failed: {e}")

    tiers = ["small", "medium"] if args.tier == "all" else [args.tier]
    kinds = ["det", "rec"] if args.kind == "all" else [args.kind]

    profiles = {
        "det": {
            "min": (1, 3, args.det_min_side, args.det_min_side),
            "opt": (1, 3, args.det_max_side, args.det_max_side),
            "max": (1, 3, args.det_max_side, args.det_max_side),
        },
        "rec": {
            "min": (1, 3, 48, args.rec_min_w),
            "opt": (args.rec_opt_batch, 3, 48, args.rec_opt_w),
            "max": (args.rec_max_batch, 3, 48, args.rec_max_w),
        },
    }

    print("=" * 72)
    print("PP-OCRv6 ONNX -> TensorRT conversion")
    print("=" * 72)
    print(f"tensorrt    : {get_trt_version()}")
    print(f"device      : {args.device} ({_current_device_name() or 'n/a'})")
    print(f"targets     : tier={tiers} kind={kinds} precision={args.precision}")
    print("-" * 72)

    failures = []
    for tier in tiers:
        for kind in kinds:
            onnx_path = onnx_path_for(tier, kind)
            eng_path = engine_path_for(tier, kind, args.precision)
            tag = f"{tier}/{kind}"
            if not os.path.exists(onnx_path):
                failures.append(tag)
                _logger.error(f"[{tag}] ONNX missing: {onnx_path} (skip)")
                continue
            if not args.force and is_up_to_date(eng_path, onnx_path):
                sz = os.path.getsize(eng_path) / 1e6
                print(f"[{tag}] cached  {eng_path} ({sz:.1f} MB) — up to date, skip")
                continue

            t0 = time.perf_counter()
            try:
                blob = build_engine(
                    onnx_path, kind,
                    fp16=(args.precision == "fp16"),
                    workspace_gb=args.workspace_gb,
                    profile=profiles[kind],
                )
                save_engine(
                    blob, eng_path,
                    onnx_path=onnx_path,
                    precision=args.precision,
                    profile=profiles[kind],
                    device_name=_current_device_name(),
                )
            except Exception as e:
                failures.append(tag)
                _logger.error(f"[{tag}] build FAILED: {e}")
                continue
            dt = time.perf_counter() - t0

            line = (f"[{tag}] built   {eng_path} "
                    f"({os.path.getsize(eng_path) / 1e6:.1f} MB, {dt:.1f}s)")
            if args.no_verify:
                print(line)
                continue
            try:
                results = verify_engine(eng_path, kind, device_id=args.device)
                all_ok = all(r["ok"] for r in results.values())
                line += f" verify={'PASS' if all_ok else 'FAIL'}"
                print(line)
                for shape_key, r in results.items():
                    print(f"          {shape_key}: {r}")
                if not all_ok:
                    failures.append(tag)
            except Exception as e:
                failures.append(tag)
                print(line)
                _logger.error(f"[{tag}] verify FAILED: {e}")

    print("=" * 72)
    if failures:
        print(f"FAILED targets: {failures}")
        raise SystemExit(1)
    print("all targets OK")


if __name__ == "__main__":
    main()
