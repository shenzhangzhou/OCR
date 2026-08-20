# -*- coding: utf-8 -*-
"""
PP-OCRv6 TensorRT inference.

A self-contained TensorRT counterpart of ``ppocrv6_onnx.py`` (which stays
untouched).  Only depends on ``tensorrt`` / ``cuda-python`` /
``opencv`` / ``numpy`` / ``pyclipper`` / ``PIL`` — no onnxruntime, no torch.

Public interface (identical to ``ppocrv6_onnx.py``):

    from ppocrv6_trt import OCR_Pure_V4

    model = OCR_Pure_V4(use_gpu=True, is_efficiency_mode=True, v5_weights_mode=True)
    texts, ocr_res = model.ocr(img, det=True, rec=True, cls=False)

Each item of ``ocr_res`` is a dict with keys ``box`` / ``text`` / ``score``
where ``score`` is the 3-tuple ``(text, avg_conf, char_conf_list)`` used by
the plate-recognition path.  ``text_detector`` / ``text_recognizer``
attribute names are kept so ``benchmark.py`` works unchanged.

Engines
-------
Serialized engines are expected at::

    models/PP-OCRv6_{tier}_{kind}_onnx/inference_{precision}.trt

built with ``convert_onnx_to_trt.py`` (default precision fp16).  When an
engine is missing and ``auto_build_engine=True`` (default) and the source
``inference.onnx`` exists next to it, the engine is built once on first
use via ``convert_onnx_to_trt.build_engine`` and cached on disk — the same
"resolve or download on demand" philosophy as the ORT module.

Known differences vs the ORT module (documented deliberately):
* TensorRT engines are GPU-only; ``use_gpu`` is accepted and ignored.
* Recognition crop width is clipped to the engine profile maximum
  (default 1440px at height 48, i.e. a 30:1 aspect ratio).  The ORT
  module instead grows the batch width without bound; on the bundled
  ``test_files`` the widest crop is 27:1 (W=1296), so behaviour is
  identical there — only pathological >30:1 crops are squished instead
  of making the batch wider (this matches upstream PaddleOCR, which
  resizes to the target width).
* ``CTCLabelDecode`` decides probabilities PER ROW (values in
  [0, 1.001]) instead of per batch: the rec network already applies
  softmax, but FP16 engines drift row sums (measured up to ~1.34) and
  can underflow sparse rows to all-zero — a batch-wide check would then
  re-softmax the whole sequence and crush char confidences to ~1e-4.
"""

from typing import List, Tuple, Union

import os
import logging
import ctypes
from pathlib import Path

import cv2
import numpy as np

try:
    import tensorrt as trt
except ImportError as _e:  # pragma: no cover - runtime dependency
    raise ImportError(
        "tensorrt is required for PP-OCRv6 TRT inference. "
        "Install it via `pip install tensorrt-cu13` (CUDA 13 wheels; "
        ">= 10.13 needed for Blackwell sm_120)."
    ) from _e

try:  # cuda-python >= 13.x: legacy ``cuda.cudart`` moved to cuda.bindings.runtime
    from cuda.bindings import runtime as cudart
except ImportError:  # pragma: no cover - cuda-python 12.x layout
    try:
        from cuda import cudart
    except ImportError as _e:
        raise ImportError(
            "cuda-python is required for PP-OCRv6 TRT inference (device memory "
            "and stream management). Install it via `pip install cuda-python`."
        ) from _e

# pyclipper is only needed by the DB post-processing (polygon unclip).
try:
    import pyclipper
except ImportError as _e:  # pragma: no cover - runtime dependency
    raise ImportError(
        "pyclipper is required for the detection (DB) post-processing. "
        "Install it via `pip install pyclipper`."
    ) from _e

from PIL import Image

try:
    from log import get_logger
    _logger = get_logger(name='ocr_ppocrv6_trt', save_log_path='date')
except Exception:  # pragma: no cover - fall back to stdlib logging if custom log pkg absent
    _logger = logging.getLogger('ocr_ppocrv6_trt')
    if not _logger.handlers:
        _logging_handler = logging.StreamHandler()
        _logging_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s'))
        _logger.addHandler(_logging_handler)
    _logger.setLevel(logging.INFO)


pwd_path = os.path.abspath(os.path.dirname(__file__))

TRT_PRECISIONS = ("fp16", "fp32")


# ---------------------------------------------------------------------------
# Engine path resolution / lazy auto-build
# ---------------------------------------------------------------------------
def engine_path_for(tier: str, kind: str, precision: str) -> str:
    """Mirror of ``convert_onnx_to_trt.engine_path_for`` (kept local so the
    inference module works even if the converter script is absent)."""
    if precision not in TRT_PRECISIONS:
        raise ValueError(f"precision must be one of {TRT_PRECISIONS}, got {precision!r}")
    return os.path.join(
        pwd_path, "models", f"PP-OCRv6_{tier}_{kind}_onnx", f"inference_{precision}.trt"
    )


def onnx_path_for(tier: str, kind: str) -> str:
    return os.path.join(pwd_path, "models", f"PP-OCRv6_{tier}_{kind}_onnx", "inference.onnx")


def _ensure_engine(
    engine_path: str,
    onnx_path: str,
    precision: str = "fp16",
    device_id: int = 0,
    auto_build: bool = True,
    workspace_gb: float = 4.0,
) -> str:
    """Return an existing engine path, auto-building it once if allowed.

    A stale sidecar (TRT version mismatch / ONNX updated) only logs a
        warning; a hard failure surfaces at deserialization time.
    """
    if os.path.exists(engine_path):
        _maybe_warn_stale(engine_path, onnx_path)
        return engine_path
    if not auto_build:
        raise FileNotFoundError(
            f"TensorRT engine not found: {engine_path}. "
            f"Build it first: python convert_onnx_to_trt.py "
            f"--tier <tier> --kind <kind> --precision {precision}"
        )
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"Neither the TensorRT engine ({engine_path}) nor the source "
            f"ONNX ({onnx_path}) exists; cannot proceed."
        )
    _logger.warning(
        f"[TRT] engine missing, auto-building once from {onnx_path} "
        f"(precision={precision}; this may take minutes, then is cached)"
    )
    import convert_onnx_to_trt as _c  # lazy: avoids import cycle with verify_engine

    kind = "det" if "_det_" in os.path.basename(os.path.dirname(engine_path)) else "rec"
    blob = _c.build_engine(
        onnx_path, kind, fp16=(precision == "fp16"), workspace_gb=workspace_gb
    )
    try:
        dev_name = ""
        err, dev = cudart.cudaGetDevice()
        if int(err) == 0:
            err2, prop = cudart.cudaGetDeviceProperties(dev)
            if int(err2) == 0:
                dev_name = prop.name
                if isinstance(dev_name, bytes):
                    dev_name = dev_name.decode()
    except Exception:
        pass
    _c.save_engine(
        blob, engine_path,
        onnx_path=onnx_path, precision=precision,
        profile=_c.DEFAULT_PROFILES[kind], device_name=dev_name,
    )
    return engine_path


def _maybe_warn_stale(engine_path: str, onnx_path: str) -> None:
    meta_p = engine_path + ".meta.json"
    if not os.path.exists(meta_p) or not os.path.exists(onnx_path):
        return
    try:
        import json

        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cur = ".".join(trt.__version__.split(".")[:2])
        built = ".".join(str(meta.get("trt_version", "")).split(".")[:2])
        if cur != built:
            _logger.warning(
                f"[TRT] {os.path.basename(engine_path)} was built with TRT {built} "
                f"but {cur} is installed; if deserialization fails rebuild with "
                f"`python convert_onnx_to_trt.py --force`"
            )
        elif meta.get("onnx_mtime") != os.path.getmtime(onnx_path):
            _logger.warning(
                f"[TRT] source ONNX for {os.path.basename(engine_path)} changed "
                f"since build; consider `python convert_onnx_to_trt.py --force`"
            )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Low-level CUDA helpers (cuda-python)
# ---------------------------------------------------------------------------
def _ck(res):
    """Check a cuda-python return value ``(err, ...)`` or bare ``err``."""
    err = res[0] if isinstance(res, (tuple, list)) else res
    if int(err) != 0:
        name = None
        try:  # new API returns (err, bytes); old API had get_error_name
            if hasattr(cudart, "cudaGetErrorName"):
                _e, _n = cudart.cudaGetErrorName(err)
                name = _n.decode() if isinstance(_n, bytes) else str(_n)
            elif hasattr(cudart, "get_error_name"):
                name = str(cudart.get_error_name(err))
        except Exception:
            pass
        raise RuntimeError(f"CUDA runtime error: {name or int(err)} ({int(err)})")


_TRT_TO_NP_DTYPE = None


def _np_dtype(trt_dtype):
    """Map a trt.DataType to a numpy dtype (only what these models need)."""
    global _TRT_TO_NP_DTYPE
    if _TRT_TO_NP_DTYPE is None:
        _TRT_TO_NP_DTYPE = {
            trt.float32: np.float32,
            trt.float16: np.float16,
            trt.int32: np.int32,
            trt.int64: np.int64,
            trt.int8: np.int8,
            trt.bool: np.bool_,
        }
    dt = _TRT_TO_NP_DTYPE.get(trt_dtype)
    if dt is None:
        raise TypeError(f"unsupported tensor dtype for host copies: {trt_dtype}")
    return dt


def _pinned_view(host_ptr: int, dtype, nbytes: int) -> np.ndarray:
    """Zero-copy numpy view over pinned (page-locked) host memory."""
    ctype = np.ctypeslib.as_ctypes_type(dtype)
    n = nbytes // np.dtype(dtype).itemsize
    return np.asarray((ctype * n).from_address(host_ptr), dtype=dtype)


# ---------------------------------------------------------------------------
# Generic TensorRT engine wrapper
# ---------------------------------------------------------------------------
class TrtEngine:
    """Serialized-engine runner for single-input networks.

    * device + pinned host buffers are allocated ONCE at the profile
      maximum (det+rec together stay < 130 MB) — zero runtime
      allocation, stable benchmark timings;
    * ``set_tensor_address`` is bound once at init (addresses never move);
    * input shapes vary per call via ``set_tensor_shape`` and output
      shapes are resolved dynamically after each bind.
    Not thread-safe (one context, one stream) — same contract as the
    ORT module's sessions.
    """

    def __init__(self, engine_path: str, device_id: int = 0):
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")
        self.engine_path = engine_path
        self._closed = False

        _ck(cudart.cudaSetDevice(device_id))
        self.device_id = device_id

        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            blob = f.read()
        self.runtime = trt.Runtime(self.logger)
        try:
            self.engine = self.runtime.deserialize_cuda_engine(blob)
        except Exception as e:
            raise RuntimeError(
                f"Failed to deserialize {engine_path} (TRT {trt.__version__}): {e}. "
                f"Engines are specific to TRT version + GPU arch — rebuild with "
                f"`python convert_onnx_to_trt.py --force`."
            ) from e
        if self.engine is None:
            raise RuntimeError(
                f"Failed to deserialize {engine_path} (TRT {trt.__version__} returned "
                f"None). Engines are specific to TRT version + GPU arch — rebuild "
                f"with `python convert_onnx_to_trt.py --force`."
            )
        self.context = self.engine.create_execution_context()

        # ---- enumerate IO tensors ----
        self.input_names = []
        self.output_names = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            elif mode == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)
        if len(self.input_names) != 1:
            raise NotImplementedError(
                f"expected a single-input network, got inputs {self.input_names}"
            )
        self.input_name = self.input_names[0]
        if self.engine.get_tensor_dtype(self.input_name) != trt.float32:
            raise NotImplementedError(
                f"input {self.input_name!r} dtype "
                f"{self.engine.get_tensor_dtype(self.input_name)} != float32; "
                f"this wrapper stages host data as float32"
            )

        # ---- profiles ----
        self._profiles = {n: self._read_profile(n) for n in self.input_names}

        # ---- allocate max-size device + pinned buffers ----
        self._dev_ptrs = {}
        self._host_ptrs = {}
        self._pinned = {}
        self._max_bytes = {}
        for name in self.input_names:
            self._alloc_tensor(name, self._profiles[name][2])
        # Outputs resolve by binding the max input shape once.
        self._set_shape(self.input_name, self._profiles[self.input_name][2])
        for name in self.output_names:
            dims = self._resolved_output_dims(name)
            self._alloc_tensor(name, dims)

        # Bind addresses once; they never change afterwards.
        for name in self._dev_ptrs:
            self.context.set_tensor_address(name, int(self._dev_ptrs[name]))

        self.stream = self._create_stream()

        _logger.info(
            f"[TrtEngine] {os.path.basename(engine_path)}: input {self.input_name!r} "
            f"profile={self._profiles[self.input_name]}, outputs {self.output_names}, "
            f"buffers {sum(self._max_bytes.values()) / 1e6:.1f} MB"
        )

    # ---- setup helpers ----
    def _create_stream(self):
        err, stream = cudart.cudaStreamCreate()
        _ck(err)
        return stream

    def _read_profile(self, name: str):
        """(min, opt, max) tuples for a (dynamic) input tensor."""
        try:
            prof = self.engine.get_tensor_profile_shape(name, 0)
            shapes = tuple(tuple(int(d) for d in s) for s in prof)
            if len(shapes) == 3:
                return shapes
        except Exception:
            pass
        shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
        return (shape, shape, shape)

    def _alloc_tensor(self, name: str, shape: Tuple[int, ...]) -> None:
        dtype = _np_dtype(self.engine.get_tensor_dtype(name))
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        err, dev_ptr = cudart.cudaMalloc(max(nbytes, 4))
        _ck(err)
        err, host_ptr = cudart.cudaMallocHost(max(nbytes, 4))
        _ck(err)
        self._dev_ptrs[name] = dev_ptr
        self._host_ptrs[name] = host_ptr
        self._pinned[name] = _pinned_view(host_ptr, dtype, max(nbytes, 4))
        self._max_bytes[name] = nbytes

    def _set_shape(self, name: str, shape) -> None:
        if hasattr(self.context, "set_tensor_shape"):
            self.context.set_tensor_shape(name, shape)
        else:  # TRT < 10.x name
            self.context.set_input_shape(name, shape)

    def _resolved_output_dims(self, name: str) -> Tuple[int, ...]:
        dims = tuple(int(d) for d in self.context.get_tensor_shape(name))
        if any(d < 0 for d in dims):
            raise RuntimeError(
                f"output {name!r} shape not resolved after binding input shape "
                f"({dims}); engine profile may be inconsistent"
            )
        return dims

    def _execute(self) -> bool:
        if hasattr(self.context, "execute_v3"):
            return bool(self.context.execute_v3(int(self.stream)))
        return bool(self.context.execute_async_v3(stream_handle=int(self.stream)))

    # ---- public API ----
    def input_profile(self, name: str = None):
        """(min, opt, max) input shapes of this engine."""
        name = name or self.input_name
        return self._profiles[name]

    def max_input_shape(self, name: str = None) -> Tuple[int, ...]:
        return self.input_profile(name)[2]

    def _check_profile(self, shape: Tuple[int, ...]) -> None:
        lo, _, hi = self._profiles[self.input_name]
        if len(shape) != len(lo):
            raise ValueError(
                f"input rank {len(shape)} != profile rank {len(lo)} for "
                f"{self.input_name!r} (got shape {shape})"
            )
        for ax, (s, mn, mx) in enumerate(zip(shape, lo, hi)):
            if not (mn <= s <= mx):
                raise ValueError(
                    f"input shape {shape} outside engine profile "
                    f"{lo}..{hi} for {self.input_name!r} "
                    f"(axis {ax}: {s} not in [{mn}, {mx}])"
                )

    def infer(self, feed: np.ndarray):
        """Run one synchronous inference; returns the single output array
        (or a list when the engine has several outputs)."""
        if self._closed:
            raise RuntimeError("TrtEngine already closed")
        arr = np.ascontiguousarray(feed, dtype=np.float32)
        shape = tuple(int(s) for s in arr.shape)
        self._check_profile(shape)

        self._set_shape(self.input_name, shape)
        # Resolve output dims for THIS input shape before enqueue.
        out_specs = [(n, self._resolved_output_dims(n)) for n in self.output_names]

        in_nbytes = arr.nbytes
        if in_nbytes > self._max_bytes[self.input_name]:
            raise ValueError(
                f"input {shape} larger ({in_nbytes}B) than allocated buffer "
                f"({self._max_bytes[self.input_name]}B)"
            )
        self._pinned[self.input_name][: in_nbytes // 4] = arr.reshape(-1)
        _ck(cudart.cudaMemcpyAsync(
            int(self._dev_ptrs[self.input_name]),
            int(self._host_ptrs[self.input_name]),
            in_nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            self.stream,
        ))

        if not self._execute():
            raise RuntimeError(f"TensorRT execution failed for input shape {shape}")

        outs = []
        for name, dims in out_specs:
            dtype = _np_dtype(self.engine.get_tensor_dtype(name))
            n = int(np.prod(dims))
            item = np.dtype(dtype).itemsize
            _ck(cudart.cudaMemcpyAsync(
                int(self._host_ptrs[name]),
                int(self._dev_ptrs[name]),
                n * item,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self.stream,
            ))
            outs.append(self._pinned[name][: n].reshape(dims).copy())

        _ck(cudart.cudaStreamSynchronize(self.stream))
        return outs[0] if len(outs) == 1 else outs

    __call__ = infer

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _ck(cudart.cudaStreamSynchronize(self.stream))
        except Exception:
            pass
        try:
            _ck(cudart.cudaStreamDestroy(self.stream))
        except Exception:
            pass
        for ptr in self._dev_ptrs.values():
            try:
                _ck(cudart.cudaFree(int(ptr)))
            except Exception:
                pass
        for ptr in self._host_ptrs.values():
            try:
                _ck(cudart.cudaFreeHost(int(ptr)))
            except Exception:
                pass
        self._dev_ptrs.clear()
        self._host_ptrs.clear()
        self._pinned.clear()
        self.context = None
        self.engine = None
        self.runtime = None

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Character dictionary resolution (no onnxruntime dependency)
# ---------------------------------------------------------------------------
def _read_dict_txt(path: str) -> List[str]:
    """Read a plain dictionary file: one character per line (no blank token)."""
    chars = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ch = line.rstrip("\n").rstrip("\r")
            if ch == "":
                continue
            chars.append(ch)
    return chars


def _parse_character_dict_from_yml(yml_path: str) -> List[str]:
    """Extract the raw character list from a PaddleOCR ``inference.yml``.

    (Copied from ``ppocrv6_onnx``; kept identical so both backends resolve
    the same dictionary.)
    """
    # 1) Prefer a real YAML parser when available.
    try:
        import yaml  # type: ignore

        with open(yml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        post = (cfg or {}).get("PostProcess") or {}
        if isinstance(post, list):
            for item in post:
                name = (item or {}).get("name")
                cd = (item or {}).get("character_dict")
                if name == "CTCLabelDecode" and isinstance(cd, list):
                    return [str(c) for c in cd]
        elif isinstance(post, dict):
            cd = post.get("character_dict")
            if isinstance(cd, list):
                return [str(c) for c in cd]
    except ImportError:
        pass
    except Exception as e:
        _logger.warning(f"[OCR_Pure_V4] yaml parse failed ({e}); using manual parser")

    # 2) Manual, tolerant parser.
    chars = []
    in_section = False
    with open(yml_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            if "character_dict:" in stripped and "CTCLabelDecode" in stripped or stripped == "character_dict:":
                if "character_dict" in stripped and (stripped.endswith("character_dict:") or "CTCLabelDecode" in stripped):
                    in_section = True
                    continue
            if not in_section:
                continue
            if stripped.startswith("- "):
                value = stripped[2:]
                if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
                    value = value[1:-1].replace("''", "'")
                elif len(value) >= 2 and value[0] == '"' and value[-1] == '"':
                    value = value[1:-1]
                chars.append(value)
            elif stripped == "":
                continue
            elif not stripped.startswith("- "):
                if chars:
                    break
    return chars


def _load_character(rec_model_dir: str) -> List[str]:
    """Resolve the recognition dictionary without onnxruntime.

    Order: local ``ppocrv6_dict.txt`` -> ``inference.yml`` beside it or in
    ``models/`` -> ONNX metadata (guarded, optional ``onnx`` package) ->
    printable-ASCII fallback.  The official PP-OCRv6 ONNX exports carry no
    metadata, and both local files already ship in this repo.
    """
    # 1) local dict txt (primary — verified 18708 chars)
    dict_txt = os.path.join(pwd_path, "models", "ppocrv6_dict.txt")
    if os.path.exists(dict_txt):
        chars = _read_dict_txt(dict_txt)
        if chars:
            _logger.info(f"[OCR_Pure_V4] loaded dictionary from {dict_txt} ({len(chars)} chars)")
            return chars

    # 2) inference.yml next to the rec model or in models/
    candidates = [
        os.path.join(rec_model_dir, "inference.yml"),
        os.path.join(pwd_path, "models", "ppocrv6_rec_inference.yml"),
    ]
    for yml_path in candidates:
        if os.path.exists(yml_path):
            chars = _parse_character_dict_from_yml(yml_path)
            if chars:
                _logger.info(f"[OCR_Pure_V4] loaded dictionary from {yml_path} ({len(chars)} chars)")
                return chars

    # 3) ONNX metadata "character" (guarded; official v6 exports have none).
    onnx_path = os.path.join(rec_model_dir, "inference.onnx")
    if os.path.exists(onnx_path):
        try:
            import onnx  # optional

            m = onnx.load(onnx_path, load_external_data=False)
            for entry in m.metadata_props:
                if entry.key == "character":
                    chars = [c for c in entry.value.split("\n") if c != ""]
                    if chars:
                        _logger.info(
                            f"[OCR_Pure_V4] loaded dictionary from ONNX metadata ({len(chars)} chars)"
                        )
                        return chars
        except ImportError:
            pass
        except Exception as e:
            _logger.warning(f"[OCR_Pure_V4] failed to read ONNX metadata: {e}")

    _logger.warning("[OCR_Pure_V4] no dictionary found; using a minimal fallback.")
    return [str(chr(i)) for i in range(32, 127)]  # printable ASCII fallback


# ---------------------------------------------------------------------------
# Detection: preprocessing
# ---------------------------------------------------------------------------
class DetPreProcess:
    """Resize (keep ratio, limit the long side) + pad to a multiple of 32 +
    ImageNet normalisation for the DB text detector.

    (Copied unchanged from ``ppocrv6_onnx``; guarantees H, W in [32, 960],
    multiples of 32, batch 1 — exactly the det engine profile.)
    """

    LIMIT_SIDE_LEN = 960
    LIMIT_TYPE = "max"
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, limit_side_len: int = 960, limit_type: str = "max"):
        self.limit_side_len = limit_side_len
        self.limit_type = limit_type

    def __call__(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (padded CHW tensor [3,H,W], resize_ratio) for a BGR uint8 image."""
        h, w = img.shape[:2]
        ratio = 1.0

        if self.limit_type == "max":
            if max(h, w) > self.limit_side_len:
                if h >= w:
                    ratio = float(self.limit_side_len) / h
                else:
                    ratio = float(self.limit_side_len) / w
        else:  # min
            if min(h, w) < self.limit_side_len:
                if h <= w:
                    ratio = float(self.limit_side_len) / h
                else:
                    ratio = float(self.limit_side_len) / w

        resize_h = int(h * ratio)
        resize_w = int(w * ratio)
        resize_h = max(int(round(resize_h / 32) * 32), 32)
        resize_w = max(int(round(resize_w / 32) * 32), 32)

        resized = cv2.resize(img, (resize_w, resize_h))
        # BGR -> RGB, HWC -> CHW, normalize.
        resized = resized[:, :, ::-1].astype(np.float32) / 255.0
        resized = (resized - self.MEAN) / self.STD
        chw = resized.transpose(2, 0, 1)
        chw = np.expand_dims(chw, axis=0).astype(np.float32)  # [1,3,H,W]
        return chw, float(h) / resize_h  # ratio of original vs resized for rescaling boxes


# ---------------------------------------------------------------------------
# Detection: post-processing (Differentiable Binarisation)
# ---------------------------------------------------------------------------
class DBPostProcess:
    """Standard PaddleOCR DB post-processing: threshold the probability map,
    find contours, and expand each contour back via polygon unclip.

    (Copied unchanged from ``ppocrv6_onnx``.)  Output boxes are 4 corner
    points (clockwise) in *original image* coords.
    """

    def __init__(
        self,
        thresh: float = 0.3,
        box_thresh: float = 0.6,
        max_candidates: int = 1000,
        unclip_ratio: float = 1.5,
        use_polygon: bool = True,
        min_size: int = 3,
    ):
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = min_size
        self.use_polygon = use_polygon

    # ---- helpers ----
    @staticmethod
    def _polygon_area(box: np.ndarray) -> float:
        """Shoelace area of a polygon (N x 2), absolute value."""
        x = box[:, 0]
        y = box[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    @staticmethod
    def _polygon_length(box: np.ndarray) -> float:
        """Perimeter of a polygon (N x 2)."""
        n = len(box)
        length = 0.0
        for i in range(n):
            length += float(np.linalg.norm(box[(i + 1) % n] - box[i]))
        return length

    @staticmethod
    def _unclip(box: np.ndarray, unclip_ratio: float) -> np.ndarray:
        """Expand a polygon ``box`` (N x 2) outward by ``unclip_ratio``.

        Mirrors PaddleOCR's ``Unclip.unclip``: distance = area * ratio / length,
        applied via ``pyclipper.PyclipperOffset`` in the original coordinate
        space (no scale_to_clipper).
        """
        box = box.astype(np.float64)
        area = DBPostProcess._polygon_area(box)
        length = DBPostProcess._polygon_length(box)
        if length <= 0:
            return box
        distance = area * unclip_ratio / length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        if not expanded or len(expanded) == 0:
            return box
        return np.array(expanded[0], dtype=np.float64)

    def _points_from_contour(self, contour) -> np.ndarray:
        pts = contour.squeeze(1).astype(np.float32) if contour.ndim == 3 else contour.astype(np.float32)
        return pts

    def _get_mini_boxes(self, contour: np.ndarray) -> Tuple[np.ndarray, float]:
        # Minimum area bounding rectangle.
        rect = cv2.minAreaRect(contour)
        points = cv2.boxPoints(rect)
        idx = np.argsort(points[:, 0])
        index_1, index_4 = idx[0], idx[1]
        index_2, index_3 = idx[2], idx[3]
        if points[index_1, 1] > points[index_4, 1]:
            index_1, index_4 = index_4, index_1
        if points[index_2, 1] > points[index_3, 1]:
            index_2, index_3 = index_3, index_2
        box = np.array(
            [points[index_1], points[index_2], points[index_3], points[index_4]],
            dtype=np.float32,
        )
        return box, min(rect[1])

    def __call__(self, pred: np.ndarray, ratio_h: float, ratio_w: float) -> np.ndarray:
        """``pred`` is the sigmoid probability map [1,1,H,W] or [H,W].

        Returns an (N, 4, 2) array of box corners in the original image space.
        """
        if pred.ndim == 4:
            pred = pred[0, 0]
        elif pred.ndim == 3:
            pred = pred[0]
        src_h, src_w = pred.shape
        # Scale factors from network input back to original image.
        dst_h, dst_w = src_h / ratio_h, src_w / ratio_w
        segmentation = (pred > self.thresh).astype(np.uint8)

        # external contours only
        contours, _ = cv2.findContours(segmentation, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        n_candidates = min(len(contours), self.max_candidates)

        boxes = []
        for i in range(n_candidates):
            contour = contours[i]
            pts = self._points_from_contour(contour)
            if pts.shape[0] < 4:
                continue
            # Score = mean probability inside the contour.
            s = min(contour.shape[0], 200)
            if s < 4:
                continue
            if self.use_polygon:
                # Use a uniform sub-sample of the contour points.
                idx = np.linspace(0, contour.shape[0] - 1, s).astype(np.int32)
                approx = contour[idx].squeeze(1).astype(np.float32)
                score = cv2.mean(pred, mask=cv2.fillPoly(
                    np.zeros(segmentation.shape, dtype=np.uint8), [contour.squeeze(1).astype(np.int32)], 1
                ))[0]
                box = self._unclip(approx, self.unclip_ratio) if len(approx) >= 4 else approx
                if len(box) < 4:
                    continue
                # Reduce to 4 corners via min area rect.
                box2, short_side = self._get_mini_boxes(box.astype(np.float32))
                if short_side < self.min_size:
                    continue
                # Re-score using the min-area box mask for stability.
                box_score = score
            else:
                box2, short_side = self._get_mini_boxes(contour)
                if short_side < self.min_size:
                    continue
                box_score = self._box_score(pred, contour)

            if box_score < self.box_thresh:
                continue

            # Scale to original image coords.
            box2[:, 0] = box2[:, 0] / ratio_w * 1.0
            box2[:, 0] = np.clip(box2[:, 0], 0, dst_w)
            box2[:, 1] = box2[:, 1] / ratio_h * 1.0
            box2[:, 1] = np.clip(box2[:, 1], 0, dst_h)
            boxes.append(box2)

        if not boxes:
            return np.zeros((0, 4, 2), dtype=np.float32)
        return np.array(boxes, dtype=np.float32)

    def _box_score(self, bitmap: np.ndarray, contour) -> float:
        """Mean probability inside the contour's min-area rectangle."""
        h, w = bitmap.shape[:2]
        pts = contour.squeeze(1) if contour.ndim == 3 else contour
        x1 = int(max(np.min(pts[:, 0]), 0))
        y1 = int(max(np.min(pts[:, 1]), 0))
        x2 = int(min(np.max(pts[:, 0]), w - 1)) + 1
        y2 = int(min(np.max(pts[:, 1]), h - 1)) + 1
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = bitmap[y1:y2, x1:x2]
        mask = np.zeros(roi.shape, dtype=np.uint8)
        # fill the polygon in the local coordinate
        local_pts = pts.copy()
        local_pts[:, 0] -= x1
        local_pts[:, 1] -= y1
        cv2.fillPoly(mask, [local_pts.astype(np.int32)], 1)
        score = (roi * mask).sum() / (mask.sum() + 1e-6)
        return float(score)


# ---------------------------------------------------------------------------
# Detection: model wrapper (TensorRT)
# ---------------------------------------------------------------------------
class TextDetector:
    """Wraps the DB detector TensorRT engine."""

    def __init__(
        self,
        engine_path: str,
        use_gpu: bool = True,
        device_id: int = 0,
        auto_build_engine: bool = True,
        workspace_gb: float = 4.0,
        precision: str = "fp16",
    ):
        onnx_path = os.path.join(os.path.dirname(os.path.abspath(engine_path)), "inference.onnx")
        engine_path = _ensure_engine(
            engine_path, onnx_path,
            precision=precision, device_id=device_id,
            auto_build=auto_build_engine, workspace_gb=workspace_gb,
        )
        self.engine = TrtEngine(engine_path, device_id=device_id)
        self.preprocess = DetPreProcess()
        self.postprocess = DBPostProcess()
        _logger.info(f"[TextDetector] loaded {engine_path}")

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Run detection on a BGR uint8 image.

        Returns ``(N, 4, 2)`` float array of box corners.
        """
        ori_h, ori_w = img.shape[:2]
        chw, ratio_w = self.preprocess(img)
        ratio_h = ratio_w  # uniform scaling
        preds = self.engine.infer(chw)
        boxes = self.postprocess(preds, ratio_h=ratio_h, ratio_w=ratio_w)
        # Final clamp to original image bounds.
        if boxes.shape[0] > 0:
            boxes[..., 0] = np.clip(boxes[..., 0], 0, ori_w)
            boxes[..., 1] = np.clip(boxes[..., 1], 0, ori_h)
        return boxes


# ---------------------------------------------------------------------------
# Recognition: CTC decoding with char-level confidence
# ---------------------------------------------------------------------------
class CTCLabelDecode:
    """CTC greedy decoding + dictionary mapping.

    (Copied from ``ppocrv6_onnx`` with ONE change: the "already
    probabilities" detection is PER ROW instead of per batch, gated on
    values fitting [0, 1.001].  The rec network applies softmax
    internally; under an FP16 engine row sums drift (measured up to
    ~1.34) and sparse rows can underflow to all-zero, and a single odd
    row must not trigger re-softmaxing the whole sequence — that would
    crush char confidences to ~1e-4.  argmax is softmax-invariant, so
    decoded text is unaffected either way.)
    """

    def __init__(self, character: List[str], use_space_char: bool = True):
        # Start from the raw dictionary characters.
        self.character = list(character)
        self.use_space_char = use_space_char
        # 1) optional space at the end (BEFORE prepending blank, per PaddleOCR).
        if use_space_char and " " not in self.character:
            self.character.append(" ")
        # 2) blank token at index 0.
        if not self.character or self.character[0] != "blank":
            self.character = ["blank"] + self.character

    def __call__(
        self, preds: np.ndarray
    ) -> List[Tuple[str, float, List[float]]]:
        """Decode a CTC output tensor of shape ``[B, T, C]`` (batch-first).

        Returns one ``(text, avg_conf, char_conf_list)`` per batch item.
        """
        if preds.ndim != 3:
            raise ValueError(f"Expected 3-D CTC output, got shape {preds.shape}")

        vocab = len(self.character)
        shape = preds.shape

        # Identify the character axis: the one whose size is closest to the
        # known vocab size. The other two are (batch, time).
        c_axis = int(np.argmin([abs(shape[i] - vocab) for i in range(3)]))
        if c_axis != 2:
            preds = np.moveaxis(preds, c_axis, 2)

        if c_axis == 0:
            preds = preds.transpose(1, 0, 2)
        elif c_axis == 1:
            preds = preds.transpose(1, 0, 2)

        batch_size = preds.shape[0]
        results = []
        for i in range(batch_size):
            row = preds[i]  # [T, C]
            # PP-OCRv6 rec applies softmax inside the network, so ``row``
            # holds per-timestep probabilities.  Decide PER ROW (not per
            # batch): FP16 engines drift row sums beyond tight epsilons
            # (measured up to ~1.34) and can underflow sparse rows to
            # all-zero, and one bad row must not force re-softmaxing the
            # whole sequence (that would crush confidences to ~1e-4).
            # Rows whose values fit [0, 1.001] are used as probabilities
            # directly; any other row is treated as logits and softmaxed.
            # argmax is invariant to softmax, so decoded text never
            # changes — only the confidence provenance.
            row_max = row.max(axis=1)
            is_prob = (row.min(axis=1) >= 0.0) & (row_max <= 1.001)
            pred_idx = row.argmax(axis=1)
            # Confidence per timestep, gathered at the argmax index only —
            # a [T] fancy-index instead of materialising a softmaxed [T, C]
            # copy (C ~ 18.7k; the full-array softmax cost ~140 ms/image).
            conf_seq = row[np.arange(len(pred_idx)), pred_idx]
            if not is_prob.all():
                # Re-softmax ONLY the offending rows (values outside [0,
                # 1.001] — logits, not probabilities).
                bad = np.flatnonzero(~is_prob)
                sm = np.exp(row[bad] - row_max[bad, None])
                sm /= sm.sum(axis=1, keepdims=True) + 1e-12
                conf_seq[bad] = sm[np.arange(len(bad)), pred_idx[bad]]
            char_conf = []
            text_chars = []
            prev = -1
            for t in range(len(pred_idx)):
                idx = int(pred_idx[t])
                if idx == 0:  # blank (index 0 by construction)
                    prev = idx
                    continue
                if idx == prev:  # collapsed duplicate
                    continue
                prev = idx
                if idx < len(self.character):
                    text_chars.append(self.character[idx])
                else:
                    text_chars.append("■")
                char_conf.append(float(conf_seq[t]))

            text = "".join(text_chars)
            avg_conf = float(np.mean(char_conf)) if char_conf else 0.0
            results.append((text, avg_conf, char_conf))
        return results


# ---------------------------------------------------------------------------
# Recognition: preprocessing + model wrapper (TensorRT)
# ---------------------------------------------------------------------------
class TextRecognizer:
    """Wraps the recognition TensorRT engine.

    Handles batched inference: crops are resized to height 48 (v6 default),
    width scaled proportionally then padded to the batch-wide maximum
    width — clipped to the engine profile maximum (default 1440px).
    """

    REC_IMG_H = 48  # PP-OCRv6 recognition input height

    def __init__(
        self,
        engine_path: str,
        character: List[str],
        use_gpu: bool = True,
        use_space_char: bool = False,
        batch_num: int = 6,
        rec_image_shape: str = "3,48,320",
        device_id: int = 0,
        auto_build_engine: bool = True,
        workspace_gb: float = 4.0,
        precision: str = "fp16",
    ):
        onnx_path = os.path.join(os.path.dirname(os.path.abspath(engine_path)), "inference.onnx")
        engine_path = _ensure_engine(
            engine_path, onnx_path,
            precision=precision, device_id=device_id,
            auto_build=auto_build_engine, workspace_gb=workspace_gb,
        )
        self.engine = TrtEngine(engine_path, device_id=device_id)
        self.decoder = CTCLabelDecode(character, use_space_char=use_space_char)
        self.batch_num = max(int(batch_num), 1)
        # target width cap
        try:
            _, img_h, img_w = [int(v) for v in rec_image_shape.split(",")]
            self.max_wh_ratio = float(img_w) / float(img_h)
        except Exception:
            self.max_wh_ratio = 320.0 / 48.0
        # Adapt to whatever profile the engine was built with.
        _, opt_shape, max_shape = self.engine.input_profile(self.engine.input_name)
        self.max_batch = int(max_shape[0])
        self.max_w = int(max_shape[3])
        if self.batch_num > self.max_batch:
            _logger.info(
                f"[TextRecognizer] batch_num {self.batch_num} > engine max batch "
                f"{self.max_batch}; effective batch {self.max_batch}"
            )
        _logger.info(
            f"[TextRecognizer] loaded {engine_path} "
            f"(max_batch={self.max_batch}, max_w={self.max_w})"
        )

    # ---- preprocessing ----
    def _resize_norm_img(self, img: np.ndarray, wh_ratio: float) -> np.ndarray:
        """Resize a single crop to height ``REC_IMG_H`` keeping its aspect
        ratio, normalise to [-1, 1], and right-pad to the batch-wide target
        width.

        Mirrors ``ppocrv6_onnx``'s ``_resize_norm_img`` with one change:
        widths are clipped to the engine profile maximum — crops wider than
        ``max_w`` are squished to ``max_w`` (upstream PaddleOCR behaviour)
        instead of growing the batch beyond the profile.
        """
        h, w = img.shape[:2]
        img_h = self.REC_IMG_H
        img_w = max(int(img_h * wh_ratio), 1)
        # scale width to match the height resize (keep aspect ratio)
        if h != img_h:
            new_w = max(int(round(w * img_h / float(h))), 1)
        else:
            new_w = max(w, 1)
        # Clip-to-profile: never exceed the engine's max width.
        if new_w > self.max_w:
            new_w = self.max_w
        if new_w > img_w:
            img_w = new_w
        img_w = min(img_w, self.max_w)
        resized = cv2.resize(img, (new_w, img_h))
        # BGR -> RGB, normalize to [-1, 1] (PaddleOCR rec default).
        resized = resized[:, :, ::-1].astype(np.float32) / 255.0
        resized = (resized - 0.5) / 0.5
        # right-pad width to img_w
        pad_w = img_w - resized.shape[1]
        if pad_w > 0:
            resized = np.pad(
                resized,
                ((0, 0), (0, pad_w), (0, 0)),
                mode="constant",
                constant_values=0,
            )
        elif pad_w < 0:  # defensive; should not happen now
            resized = resized[:, :img_w, :]
        chw = resized.transpose(2, 0, 1).astype(np.float32)  # [C,H,W]
        return chw

    def _preprocess_batch(self, imgs: List[np.ndarray]) -> Tuple[np.ndarray, List[float]]:
        """Resize each crop to height 48 preserving aspect ratio, then pad all
        to the batch-wide maximum width (clipped to the engine profile)."""
        wh_ratios = []
        for img in imgs:
            h, w = img.shape[:2]
            wh_ratios.append(float(w) / float(h) if h else 1.0)
        # Widest ratio in the batch, capped both by the ORT module's sane
        # bound (max_wh_ratio*2+1) and by the engine profile (max_w/48).
        max_ratio = max(wh_ratios) if wh_ratios else self.max_wh_ratio
        ratio_cap = min(self.max_wh_ratio * 2 + 1, self.max_w / float(self.REC_IMG_H))
        max_ratio = max(min(max_ratio, ratio_cap), 1.0)

        resized_list = [self._resize_norm_img(img, max_ratio) for img in imgs]
        # Align widths: right-pad any shorter tensor to the batch max width.
        max_w = max(t.shape[2] for t in resized_list)
        aligned = []
        for t in resized_list:
            if t.shape[2] < max_w:
                t = np.pad(
                    t,
                    ((0, 0), (0, 0), (0, max_w - t.shape[2])),
                    mode="constant",
                    constant_values=0,
                )
            aligned.append(t)
        batch = np.stack(aligned, axis=0).astype(np.float32)
        return batch, wh_ratios

    # ---- inference ----
    def _infer(self, batch: np.ndarray) -> np.ndarray:
        return self.engine.infer(batch)

    def recognize(self, imgs: List[np.ndarray]) -> List[Tuple[str, float, List[float]]]:
        """Recognise a list of BGR/gray uint8 image crops.

        Returns one ``(text, avg_conf, char_conf_list)`` per input image.
        """
        norm_imgs = []
        for img in imgs:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            norm_imgs.append(img)
        if not norm_imgs:
            return []

        eff_batch = min(self.batch_num, self.max_batch)
        results: List[Tuple[str, float, List[float]]] = [None] * len(norm_imgs)  # type: ignore[list-item]
        for begin in range(0, len(norm_imgs), eff_batch):
            batch_imgs = norm_imgs[begin: begin + eff_batch]
            batch, _ = self._preprocess_batch(batch_imgs)
            preds = self._infer(batch)
            decoded = self.decoder(preds)
            for j, item in enumerate(decoded):
                results[begin + j] = item
        return results

    # convenience wrappers returning the legacy (text, score) tuples.
    def __call__(self, imgs: List[np.ndarray]) -> List[Tuple[str, float]]:
        decoded = self.recognize(imgs)
        return [(t, c) for (t, c, _) in decoded]


# ---------------------------------------------------------------------------
# Helpers for cropping / sorting boxes
# ---------------------------------------------------------------------------
def _get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Perspective-warp the quadrilateral ``points`` out of ``img`` into an
    upright rectangular crop (PaddleOCR's standard ``get_rotate_crop_image``).

    (Copied unchanged from ``ppocrv6_onnx``.)
    """
    pts = np.array(points, dtype=np.float32).reshape(4, 2)
    img_crop_width = int(
        max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))
    )
    img_crop_height = int(
        max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))
    )
    if img_crop_width <= 1 or img_crop_height <= 1:
        # fallback: axis-aligned bounding rect
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        return img[y: y + h, x: x + w]
    pts_std = np.float32(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    )
    m = cv2.getPerspectiveTransform(pts, pts_std)
    dst_img = cv2.warpPerspective(
        img,
        m,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    # If the crop ended up tall and narrow, rotate it upright.
    dst_h, dst_w = dst_img.shape[:2]
    if dst_h * 1.0 / dst_w >= 1.5:
        dst_img = np.rot90(dst_img)
    return dst_img


def _order_boxes_clockwise(boxes: np.ndarray) -> np.ndarray:
    """Sort DB boxes top-to-bottom, left-to-right (PaddleOCR default)."""
    if boxes.shape[0] == 0:
        return boxes
    left = np.average(boxes[:, :, 0], axis=1)
    top = np.average(boxes[:, :, 1], axis=1)
    idx = np.lexsort((left, top))  # primary: top, secondary: left
    return boxes[idx]


# ---------------------------------------------------------------------------
# Image loading helper
# ---------------------------------------------------------------------------
MatLike = np.ndarray


def load_image(img: Union[str, "Image.Image", MatLike, Path, bytes]) -> np.ndarray:
    """Load ``img`` (path / PIL.Image / numpy / Path / bytes) into a BGR uint8
    numpy array.  (Copied unchanged from ``ppocrv6_onnx``.)"""
    if isinstance(img, np.ndarray):
        out = img
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        elif out.shape[2] == 4:
            out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
        return out
    if isinstance(img, (bytes, bytearray)):
        arr = np.frombuffer(img, np.uint8)
        out = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if out is None:
            raise ValueError("Failed to decode image from bytes")
        return out
    if isinstance(img, Image.Image):
        out = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return out
    if isinstance(img, Path):
        img = str(img)
    if isinstance(img, str):
        out = cv2.imread(img, cv2.IMREAD_COLOR)
        if out is None:
            try:
                pil = Image.open(img).convert("RGB")
                out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            except Exception as e:
                raise FileNotFoundError(f"Failed to read image: {img}") from e
        return out
    raise TypeError(f"Unsupported image type: {type(img)}")


# ---------------------------------------------------------------------------
# Top-level OCR system (TensorRT)
# ---------------------------------------------------------------------------
class OCR_Pure_V4:
    """TensorRT counterpart of the ONNX ``OCR_Pure_V4``.

    Model tier selection — **defaults to the highest tier (medium)**:
        is_efficiency_mode=False (default) -> PP-OCRv6 medium  (最高精度, ~34.5M)
        is_efficiency_mode=True            -> PP-OCRv6 small   (轻量, ~7.7M)

    Legacy kwargs ``use_gpu`` / ``v5_weights_mode`` / ``use_angle_cls`` are
    accepted for drop-in compatibility (``use_gpu`` is ignored: TensorRT
    always runs on the GPU).  New kwargs: ``precision`` ("fp16"|"fp32",
    default "fp16"), ``device_id`` (default 0), ``auto_build_engine``
    (default True — build missing engines once from the local ONNX),
    ``workspace_gb`` (builder workspace when auto-building, default 4).
    """

    def __init__(self, **kwargs):
        use_gpu = bool(kwargs.get("use_gpu", True))
        is_efficiency_mode = bool(kwargs.get("is_efficiency_mode", False))
        if not use_gpu:
            _logger.info("[OCR_Pure_V4] use_gpu=False ignored: TensorRT backend always runs on GPU")
        self.use_gpu = True
        self.use_angle_cls = bool(kwargs.get("use_angle_cls", False))

        precision = str(kwargs.get("precision", "fp16")).lower()
        if precision not in TRT_PRECISIONS:
            raise ValueError(f"precision must be one of {TRT_PRECISIONS}, got {precision!r}")
        self.precision = precision
        self.device_id = int(kwargs.get("device_id", 0))
        auto_build = bool(kwargs.get("auto_build_engine", True))
        workspace_gb = float(kwargs.get("workspace_gb", 4.0))

        # 默认使用最高精度等级 medium；is_efficiency_mode=True 时降级为 small。
        tier = "small" if is_efficiency_mode else "medium"
        _logger.info(
            f"[OCR_Pure_V4] using PP-OCRv6 {tier} TensorRT engine "
            f"(precision={precision}, device={self.device_id})"
        )

        # Resolve engine paths (auto-build once from local ONNX if missing).
        det_engine_path = _ensure_engine(
            engine_path_for(tier, "det", precision),
            onnx_path_for(tier, "det"),
            precision=precision, device_id=self.device_id,
            auto_build=auto_build, workspace_gb=workspace_gb,
        )
        rec_engine_path = _ensure_engine(
            engine_path_for(tier, "rec", precision),
            onnx_path_for(tier, "rec"),
            precision=precision, device_id=self.device_id,
            auto_build=auto_build, workspace_gb=workspace_gb,
        )

        # Character dictionary (local files first; no onnxruntime needed).
        character = _load_character(os.path.dirname(rec_engine_path))

        # Build sub-models.
        self.text_detector = TextDetector(
            det_engine_path,
            device_id=self.device_id,
            precision=precision,
        )
        self.text_recognizer = TextRecognizer(
            rec_engine_path,
            character,
            use_space_char=True,
            batch_num=int(kwargs.get("rec_batch_num", 6)),
            device_id=self.device_id,
            precision=precision,
        )

    # ---- main entry point ----
    def ocr(
        self,
        img: Union[str, "Image.Image", MatLike, Path, bytes],
        det: bool = True,
        rec: bool = True,
        cls: bool = True,
    ) -> Tuple[List[str], List[dict]]:
        """Perform OCR on the input image (same contract as the ORT module)."""
        img = load_image(img)

        if det and rec:
            return self._full_ocr(img)
        if det and not rec:
            return self._detect_only(img)
        # only rec
        return self._recognize_only(img)

    # ---- branches ----
    def _full_ocr(self, img: np.ndarray) -> Tuple[List[str], List[dict]]:
        boxes = self.text_detector(img)
        boxes = _order_boxes_clockwise(boxes)
        if boxes.shape[0] == 0:
            return [], []
        crops = [_get_rotate_crop_image(img, b) for b in boxes]
        decoded = self.text_recognizer.recognize(crops)
        ocr_res = [
            {
                "box": box.tolist(),
                "text": text,
                # 3-tuple score for char-level confidence compatibility.
                "score": (text, avg_conf, char_conf),
            }
            for box, (text, avg_conf, char_conf) in zip(boxes, decoded)
        ]
        texts = [x["text"] for x in ocr_res]
        return texts, ocr_res

    def _detect_only(self, img: np.ndarray) -> Tuple[List[str], List[dict]]:
        boxes = self.text_detector(img)
        boxes = _order_boxes_clockwise(boxes)
        ocr_res = [{"box": b.tolist()} for b in boxes]
        return [], ocr_res

    def _recognize_only(self, img: Union[np.ndarray, List[np.ndarray]]) -> Tuple[List[str], List[dict]]:
        if not isinstance(img, list):
            img = [img]
        decoded = self.text_recognizer.recognize(img)
        ocr_res = [
            {
                "text": text,
                "score": (text, avg_conf, char_conf),
            }
            for (text, avg_conf, char_conf) in decoded
        ]
        return [], ocr_res

    # ``__call__`` is used internally by the legacy pipeline (TextSystem.__call__).
    def __call__(self, img: np.ndarray, cls: bool = True) -> Tuple[np.ndarray, List[Tuple[str, float, List[float]]]]:
        """Detection + recognition on a pre-loaded image. Returns (boxes, decoded)."""
        boxes = self.text_detector(img)
        boxes = _order_boxes_clockwise(boxes)
        if boxes.shape[0] == 0:
            return boxes, []
        crops = [_get_rotate_crop_image(img, b) for b in boxes]
        decoded = self.text_recognizer.recognize(crops)
        return boxes, decoded


# Public alias for clarity if callers want the v6-specific name.
OCR_Pure_V6 = OCR_Pure_V4


# ---------------------------------------------------------------------------
# Optional draw helper (parity with the ONNX module)
# ---------------------------------------------------------------------------
def draw_ocr_boxes(
    origin_img: Union[str, "Image.Image", MatLike, Path, bytes],
    ocr_result: List[dict],
    saved_img_path: str = "draw_ocr.jpg",
) -> np.ndarray:
    """Draw the OCR results on the input image and save the result.

    (Copied unchanged from ``ppocrv6_onnx``.)
    """
    origin_img = load_image(origin_img)
    img = origin_img[:, :, ::-1]  # BGR -> RGB for drawing
    for res in ocr_result:
        box = res.get("box")
        if box is None:
            continue
        pts = np.array(box, dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
        text = res.get("text", "")
        x = pts[:, 0].min()
        y = pts[:, 1].min()
        cv2.putText(img, text, (int(x), max(int(y) - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    out = img[:, :, ::-1]  # RGB -> BGR
    cv2.imwrite(saved_img_path, out)
    return out


__all__ = [
    "OCR_Pure_V4",
    "OCR_Pure_V6",
    "TextDetector",
    "TextRecognizer",
    "DBPostProcess",
    "CTCLabelDecode",
    "TrtEngine",
    "load_image",
    "draw_ocr_boxes",
    "engine_path_for",
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    tier = "small"  # "medium"  # medium = 最高精度等级 (is_efficiency_mode=False)
    print(f"[self-test] instantiating PP-OCRv6 {tier} TensorRT OCR_Pure_V4 ...")
    model = OCR_Pure_V4(use_gpu=True, is_efficiency_mode=True, v5_weights_mode=True)

    # Allow an optional image path argument.
    if len(sys.argv) > 1:
        path = sys.argv[1]
        print(f"[self-test] running det+rec on {path}")
        texts, res = model.ocr(path, det=True, rec=True, cls=False)
        for item in res:
            print(f"  box={item.get('box')} text={item.get('text')!r} score={item.get('score')}")
        print(f"texts={texts}")

        # only-rec path (single numpy crop)
        arr = load_image(path)
        _, rec_only = model.ocr(arr, det=False, rec=True, cls=False)
        first_text = rec_only[0]['text'] if rec_only else 'n/a'
        print(f"[self-test] only-rec produced {len(rec_only)} item(s); "
              f"first text={first_text!r}")

        # warm-up compatibility: text_recognizer(list of np)
        out = model.text_recognizer([arr])
        print(f"[self-test] text_recognizer(list) -> {len(out)} item(s)")
    else:
        # Structural check without a real image: random 64x320 BGR crop.
        arr = np.random.randint(0, 255, (48, 320, 3), dtype=np.uint8)
        _, res = model.ocr(arr, det=False, rec=True, cls=False)
        print(f"[self-test] only-rec on random image -> {len(res)} item(s)")
        if res:
            print(f"  keys={list(res[0].keys())}")
            print(f"  text={res[0]['text']!r}")
            print(f"  score(type={type(res[0]['score']).__name__})={res[0]['score']}")
        # Verify score is a 3-tuple (char-level confidence contract).
        assert res and isinstance(res[0]["score"], (list, tuple)) and len(res[0]["score"]) == 3, (
            "score must be a 3-tuple (text, avg_conf, char_conf_list) for plate compatibility"
        )
        print("[self-test] OK: score is a 3-tuple; interface contract satisfied.")

    print("[self-test] done.")
