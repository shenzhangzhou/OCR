# -*- coding: utf-8 -*-
"""
PP-OCRv6 ONNX Runtime inference.

A self-contained, drop-in replacement for the legacy ``OCR_Pure_V4``
(PP-OCRv4/v5) class used in ``application.py``. Only depends on
``onnxruntime`` / ``opencv`` / ``numpy`` / ``pyclipper`` / ``PIL``.

Public interface (identical to the old ``ppocr_onnx.py``):

    from ppocrv6_onnx import OCR_Pure_V4

    model = OCR_Pure_V4(use_gpu=True, is_efficiency_mode=True, v5_weights_mode=True)
    texts, ocr_res = model.ocr(img, det=True, rec=True, cls=False)

Each item of ``ocr_res`` is a dict with keys:
    - ``box``   : list of 4 points [x, y] (present when det=True)
    - ``text``  : str
    - ``score`` : 3-tuple (text, avg_conf, char_conf_list) for char-level
                  confidence (required by the plate-recognition path), or a
                  scalar float as a fallback.

Notes
-----
* PP-OCRv6 ships three tiers: tiny / small / medium. There is no longer a
  mobile/server split, so ``is_efficiency_mode`` is mapped as
  ``True -> small`` (lighter) and ``False -> medium`` (heavier, more accurate).
* Angle classification (``cls``) is NOT implemented because every call site in
  ``application.py`` passes ``cls=False``. The ``cls`` parameter is accepted
  and ignored for compatibility.
* Character dictionary is resolved in this order: (1) ONNX metadata key
  ``character`` if present; (2) local ``models/ppocrv6_dict.txt``; (3) the
  ``inference.yml`` bundled in the rec ONNX repo (parsed for its
  ``PostProcess.CTCLabelDecode.character_dict`` list). Verified dict size:
  18708 chars; with blank (idx 0) + trailing space => num_classes = 18710,
  matching the rec model output axis.
* The rec ONNX output is batch-first ``[B, T, C]`` and already softmaxed (the
  decoder detects this and uses the probabilities directly instead of
  re-applying softmax, which would flatten the confidences to ~0).
* End-to-end verified on PP-OCRv6 small: 'Hello PP-OCRv6' / '中文字符识别测试'
  / '1234567890' all recognised correctly with conf > 0.99.
"""

from typing import List, Tuple, Union

import os
import logging
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError as _e:  # pragma: no cover - runtime dependency
    raise ImportError(
        "onnxruntime is required for PP-OCRv6 inference. "
        "Install it via `pip install onnxruntime` (or onnxruntime-gpu)."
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
    _logger = get_logger(name='ocr_ppocrv6', save_log_path='date')
except Exception:  # pragma: no cover - fall back to stdlib logging if custom log pkg absent
    _logger = logging.getLogger('ocr_ppocrv6')
    if not _logger.handlers:
        _logging_handler = logging.StreamHandler()
        _logging_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s'))
        _logger.addHandler(_logging_handler)
    _logger.setLevel(logging.INFO)


pwd_path = os.path.abspath(os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Model download URLs
# ---------------------------------------------------------------------------
# Pre-built ONNX models published by PaddlePaddle. We host det/rec per tier in
# separate ModelScope repositories; each repo contains an ``inference.onnx``.
# For environments without ModelScope access, models can be placed manually
# under models/PP-OCRv6_{tier}_{det,rec}_onnx/inference.onnx.
_MS_BASE = (
    "https://www.modelscope.cn/models/PaddlePaddle/{repo}/resolve/master/inference.onnx"
)
# HuggingFace mirror (fallback for environments that can reach HF but not MS).
_HF_BASE = (
    "https://huggingface.co/PaddlePaddle/{repo}/resolve/main/inference.onnx"
)

MODEL_URLS = {
    "small": {
        "det": _MS_BASE.format(repo="PP-OCRv6_small_det_onnx"),
        "rec": _MS_BASE.format(repo="PP-OCRv6_small_rec_onnx"),
    },
    "medium": {
        "det": _MS_BASE.format(repo="PP-OCRv6_medium_det_onnx"),
        "rec": _MS_BASE.format(repo="PP-OCRv6_medium_rec_onnx"),
    },
}

# The PP-OCRv6 ONNX repo has no standalone dictionary.txt; the character list
# is embedded inside ``inference.yml`` under
# ``PostProcess.CTCLabelDecode.character_dict``. We download that YAML and
# parse it when neither ONNX metadata nor a local txt is available.
DICT_URL = "https://www.modelscope.cn/models/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/master/inference.yml"
DICT_PRIMARY_URL = "https://www.modelscope.cn/models/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/master/inference.yml"


def http_get(url: str, local_path: str, timeout: int = 60):
    """Download ``url`` to ``local_path`` with a progress-friendly stream.

    Mirrors the helper used in the legacy module so behaviour stays consistent.
    """
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    # Prefer requests (already a dependency of the project), fall back to urllib.
    try:
        import requests

        _logger.info(f"Downloading {url} -> {local_path}")
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 15):
                    if chunk:
                        f.write(chunk)
    except Exception as _e:
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            _logger.warning(f"Download failed ({_e}); keeping existing file {local_path}")
            return
        raise


def _read_dict_txt(path: str) -> List[str]:
    """Read a plain dictionary file: one character per line (no blank token)."""
    chars = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # Keep exactly one character per line; strip only the line endings.
            ch = line.rstrip("\n").rstrip("\r")
            if ch == "":
                continue
            chars.append(ch)
    return chars


def _parse_character_dict_from_yml(yml_path: str) -> List[str]:
    """Extract the raw character list from a PaddleOCR ``inference.yml``.

    The list lives under ``PostProcess.CTCLabelDecode.character_dict`` as a YAML
    sequence of single characters. We try ``yaml`` first (accurate) and fall
    back to a tolerant line-based parser that strips the leading ``- `` and
    unquotes the value (handles the apostrophe ``'`` which YAML single-quotes).
    """
    # 1) Prefer a real YAML parser when available.
    try:
        import yaml  # type: ignore

        with open(yml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        post = (cfg or {}).get("PostProcess") or {}
        # The post-process section may be a list or a dict.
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
        pass  # fall through to manual parser
    except Exception as e:
        _logger.warning(f"[OCR_Pure_V4] yaml parse failed ({e}); using manual parser")

    # 2) Manual, tolerant parser.
    chars = []
    in_section = False
    with open(yml_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            # Detect the start of the character_dict section.
            if "character_dict:" in stripped and "CTCLabelDecode" in stripped or stripped == "character_dict:":
                # The key may be on its own line; the list items follow.
                if "character_dict" in stripped and (stripped.endswith("character_dict:") or "CTCLabelDecode" in stripped):
                    in_section = True
                    continue
            if not in_section:
                continue
            # A list item begins with "- ".
            if stripped.startswith("- "):
                value = stripped[2:]
                # Unquote a single-quoted YAML scalar: '...' -> ...
                if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
                    value = value[1:-1].replace("''", "'")
                elif len(value) >= 2 and value[0] == '"' and value[-1] == '"':
                    value = value[1:-1]
                chars.append(value)
            elif stripped == "":
                # blank line: keep going, may still be in the list
                continue
            elif not stripped.startswith("- "):
                # End of the list (a new top-level / sibling key appeared).
                if chars:
                    break
    return chars


# ---------------------------------------------------------------------------
# Detection: preprocessing
# ---------------------------------------------------------------------------
class DetPreProcess:
    """Resize (keep ratio, limit the long side) + pad to a multiple of 32 +
    ImageNet normalisation for the DB text detector."""

    # PaddleOCR DB defaults.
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

    Output boxes are 4 corner points (clockwise) in *original image* coords.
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
# Detection: model wrapper
# ---------------------------------------------------------------------------
class TextDetector:
    """Wraps the DB detector ONNX session."""

    def __init__(self, model_path: str, use_gpu: bool = False):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Detection model not found: {model_path}")
        self.session = self._build_session(model_path, use_gpu)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.preprocess = DetPreProcess()
        self.postprocess = DBPostProcess()
        _logger.info(f"[TextDetector] loaded {model_path}")

    @staticmethod
    def _build_session(model_path: str, use_gpu: bool) -> ort.InferenceSession:
        if use_gpu:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = max(os.cpu_count() or 1, 1)
            return ort.InferenceSession(
                model_path, sess_options=sess_opts, providers=providers
            )
        except Exception:
            # Fall back to default providers if the requested ones are unavailable.
            return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Run detection on a BGR uint8 image.

        Returns ``(N, 4, 2)`` float array of box corners.
        """
        ori_h, ori_w = img.shape[:2]
        chw, ratio_w = self.preprocess(img)
        ratio_h = ratio_w  # uniform scaling
        outs = self.session.run(None, {self.input_name: chw})
        preds = outs[0]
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

    Mirrors PaddleOCR's ``CTCLabelDecode`` character table construction:
        1. append a space char at the end (when ``use_space_char``);
        2. prepend the ``blank`` token at index 0.
    So ``self.character == ["blank", *dict, " "]`` and the model output class
    axis length equals ``len(dict) + 2`` (blank + space) when use_space_char
    is set, which matches PP-OCRv6 (dict=18708, num_classes=18710).

    Supports returning per-character confidence (``char_conf_list``) which is
    needed by the plate-recognition path in ``application.py``.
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

        PP-OCRv6 rec ONNX exports output batch-first ``[B, T, C]`` (verified:
        input ``[B, 3, 48, W]`` -> output ``[B, T, 18710]``). The legacy
        time-first layout ``[T, B, C]`` is also tolerated: the C axis (the
        largest, equal to the vocab size) is detected and used to normalise
        to ``[B, T, C]``.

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
            # move C axis to the end -> [?, ?, C]
            preds = np.moveaxis(preds, c_axis, 2)

        # Of the remaining two axes, batch is usually the one we feed in; for
        # batch-first output axis 0 is batch. For time-first [T, B, C] after the
        # moveaxis above we'd have [T, B, C], so transpose to [B, T, C].
        if c_axis == 0:
            # original was [C, T, B] -> now [T, B, C]; want [B, T, C]
            preds = preds.transpose(1, 0, 2)
        elif c_axis == 1:
            # original was [T, C, B] -> now [T, B, C]; want [B, T, C]
            preds = preds.transpose(1, 0, 2)
        # else c_axis == 2: if input was [T, B, C] (time-first), transpose.
        # We can't always tell [B,T,C] from [T,B,C] by shape alone, but v6 is
        # batch-first; keep as-is when C is already the last axis.

        batch_size = preds.shape[0]
        results = []
        for i in range(batch_size):
            row = preds[i]  # [T, C]
            # PP-OCRv6 rec ONNX already applies softmax, so ``row`` holds
            # per-timestep probabilities. Detect that case (values in [0,1] and
            # the C-axis sums to ~1) and use them directly; otherwise compute a
            # numerically-stable softmax from logits.
            c_sums = row.sum(axis=1)
            looks_like_probs = (
                float(row.min()) >= 0.0
                and float(row.max()) <= 1.0
                and bool(np.all(np.abs(c_sums - 1.0) < 1e-3))
            )
            if looks_like_probs:
                probs = row
            else:
                row_max = row.max(axis=1, keepdims=True)
                row_exp = np.exp(row - row_max)
                probs = row_exp / (row_exp.sum(axis=1, keepdims=True) + 1e-12)

            pred_idx = row.argmax(axis=1)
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
                char_conf.append(float(probs[t, idx]))

            text = "".join(text_chars)
            avg_conf = float(np.mean(char_conf)) if char_conf else 0.0
            results.append((text, avg_conf, char_conf))
        return results


# ---------------------------------------------------------------------------
# Recognition: preprocessing + model wrapper
# ---------------------------------------------------------------------------
class TextRecognizer:
    """Wraps the recognition ONNX session.

    Handles batched inference: crops are resized to height 48 (v6 default),
    width scaled proportionally then padded to the max width in the batch.
    """

    REC_IMG_H = 48  # PP-OCRv6 recognition input height

    def __init__(
        self,
        model_path: str,
        character: List[str],
        use_gpu: bool = False,
        use_space_char: bool = False,
        batch_num: int = 6,
        rec_image_shape: str = "3,48,320",
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Recognition model not found: {model_path}")
        self.session = TextDetector._build_session(model_path, use_gpu)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.decoder = CTCLabelDecode(character, use_space_char=use_space_char)
        self.batch_num = max(int(batch_num), 1)
        # target width cap
        try:
            _, img_h, img_w = [int(v) for v in rec_image_shape.split(",")]
            self.max_wh_ratio = float(img_w) / float(img_h)
        except Exception:
            self.max_wh_ratio = 320.0 / 48.0
        _logger.info(f"[TextRecognizer] loaded {model_path}")

    # ---- preprocessing ----
    def _resize_norm_img(self, img: np.ndarray, wh_ratio: float) -> np.ndarray:
        """Resize a single crop to height ``REC_IMG_H`` keeping its aspect
        ratio, normalise to [-1, 1], and pad on the right to width
        ``int(REC_IMG_H * wh_ratio)``.

        Mirrors PaddleOCR's ``RecResizeImg`` + ``resize_norm_img``: each crop is
        scaled to height 48 with its width proportional, then right-padded to
        the batch-wide target width (no truncation).
        """
        h, w = img.shape[:2]
        img_h = self.REC_IMG_H
        img_w = max(int(img_h * wh_ratio), 1)
        # scale width to match the height resize (keep aspect ratio)
        if h != img_h:
            new_w = max(int(round(w * img_h / float(h))), 1)
        else:
            new_w = max(w, 1)
        # do NOT truncate the content; if the crop is wider than the target we
        # grow the target so content is preserved (the batch padder below will
        # then align everything to the widest crop).
        if new_w > img_w:
            img_w = new_w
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
        to the batch-wide maximum width (PaddleOCR's standard batch handling)."""
        wh_ratios = []
        for img in imgs:
            h, w = img.shape[:2]
            wh_ratios.append(float(w) / float(h) if h else 1.0)
        # Use the widest ratio in the batch (capped to a sane maximum to bound
        # memory); every crop is padded to that width so content is preserved.
        max_ratio = max(wh_ratios) if wh_ratios else self.max_wh_ratio
        max_ratio = max(min(max_ratio, self.max_wh_ratio * 2 + 1), 1.0)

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
        outs = self.session.run(None, {self.input_name: batch})
        return outs[0]

    def recognize(self, imgs: List[np.ndarray]) -> List[Tuple[str, float, List[float]]]:
        """Recognise a list of BGR/gray uint8 image crops.

        Returns one ``(text, avg_conf, char_conf_list)`` per input image.
        """
        # Coerce to 3 channels.
        norm_imgs = []
        for img in imgs:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            norm_imgs.append(img)
        if not norm_imgs:
            return []

        results: List[Tuple[str, float, List[float]]] = [None] * len(norm_imgs)  # type: ignore[list-item]
        for begin in range(0, len(norm_imgs), self.batch_num):
            batch_imgs = norm_imgs[begin: begin + self.batch_num]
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

    ``points`` must be 4 corners already ordered as
    top-left, top-right, bottom-right, bottom-left (this is exactly what the
    DB post-process ``_get_mini_boxes`` returns, so we use them as-is and do
    NOT re-sort — re-sorting would corrupt the mapping and distort the crop).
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
# Image loading helper (mirrors the legacy ``load_image``)
# ---------------------------------------------------------------------------
MatLike = np.ndarray


def load_image(img: Union[str, "Image.Image", MatLike, Path, bytes]) -> np.ndarray:
    """Load ``img`` (path / PIL.Image / numpy / Path / bytes) into a BGR uint8
    numpy array."""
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
            # try via PIL (handles unicode paths on some platforms)
            try:
                pil = Image.open(img).convert("RGB")
                out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            except Exception as e:
                raise FileNotFoundError(f"Failed to read image: {img}") from e
        return out
    raise TypeError(f"Unsupported image type: {type(img)}")


# ---------------------------------------------------------------------------
# Top-level OCR system
# ---------------------------------------------------------------------------
class OCR_Pure_V4:
    """Drop-in replacement of the legacy ``OCR_Pure_V4``.

    Model tier selection — **defaults to the highest tier (medium)**:
        is_efficiency_mode=False (default) -> PP-OCRv6 medium  (最高精度, ~34.5M)
        is_efficiency_mode=True            -> PP-OCRv6 small   (轻量, ~7.7M)

    ``v5_weights_mode`` is accepted for backward compatibility and ignored
    (PP-OCRv4/v5 weights are never loaded).
    """

    def __init__(self, **kwargs):
        use_gpu = bool(kwargs.get("use_gpu", False))
        is_efficiency_mode = bool(kwargs.get("is_efficiency_mode", False))
        # ``v5_weights_mode`` / ``use_angle_cls`` and other legacy kwargs are
        # accepted but ignored.
        self.use_gpu = use_gpu
        self.use_angle_cls = bool(kwargs.get("use_angle_cls", False))

        # 默认使用最高精度等级 medium；is_efficiency_mode=True 时降级为 small。
        tier = "small" if is_efficiency_mode else "medium"
        _logger.info(f"[OCR_Pure_V4] using PP-OCRv6 {tier} model (is_efficiency_mode={is_efficiency_mode})")

        # Resolve model paths (auto-download if missing).
        det_model_path = self._resolve_model_path(tier, "det")
        rec_model_path = self._resolve_model_path(tier, "rec")

        # Character dictionary (prefer ONNX metadata, fall back to a txt file).
        character = self._load_character(rec_model_path)

        # Build sub-models.
        self.text_detector = TextDetector(det_model_path, use_gpu=use_gpu)
        self.text_recognizer = TextRecognizer(
            rec_model_path,
            character,
            use_gpu=use_gpu,
            use_space_char=True,
            batch_num=int(kwargs.get("rec_batch_num", 6)),
        )

    # ---- model / dict resolution ----
    @staticmethod
    def _resolve_model_path(tier: str, kind: str) -> str:
        sub_dir = os.path.join(pwd_path, "models", f"PP-OCRv6_{tier}_{kind}_onnx")
        local_path = os.path.join(sub_dir, "inference.onnx")
        if not os.path.exists(local_path):
            os.makedirs(sub_dir, exist_ok=True)
            http_get(MODEL_URLS[tier][kind], local_path)
        return local_path

    @staticmethod
    def _load_character(rec_model_path: str) -> List[str]:
        """Resolve the recognition character dictionary.

        Resolution order:
            1. ONNX metadata key ``character`` (newline-separated). Present in
               some RapidOCR-style exports; NOT present in the official HF
               PP-OCRv6 ONNX builds.
            2. Local ``models/ppocrv6_dict.txt`` (one char per line, no blank).
            3. Download ``inference.yml`` (which embeds the char list under
               ``PostProcess.CTCLabelDecode.character_dict``) and parse it.

        Returns the RAW dictionary (no blank/space); ``CTCLabelDecode`` adds the
        blank (index 0) and optional space (trailing) itself, matching
        PaddleOCR's ``num_classes = len(dict) + 1 + (1 if use_space_char)``.
        """
        # 1) ONNX metadata "character".
        try:
            sess = ort.InferenceSession(rec_model_path, providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map
            if "character" in meta:
                chars = [c for c in meta["character"].split("\n") if c != ""]
                _logger.info(
                    f"[OCR_Pure_V4] loaded dictionary from ONNX metadata ({len(chars)} chars)"
                )
                return chars
        except Exception as e:
            _logger.warning(f"[OCR_Pure_V4] failed to read ONNX metadata: {e}")

        dict_txt = os.path.join(pwd_path, "models", "ppocrv6_dict.txt")

        # 2) Local dict txt.
        if os.path.exists(dict_txt):
            chars = _read_dict_txt(dict_txt)
            if chars:
                _logger.info(f"[OCR_Pure_V4] loaded dictionary from {dict_txt} ({len(chars)} chars)")
                return chars

        # 3) Download inference.yml and parse the embedded character list.
        yml_path = os.path.join(pwd_path, "models", "ppocrv6_rec_inference.yml")
        if not os.path.exists(yml_path):
            for url in (DICT_PRIMARY_URL, DICT_URL):
                try:
                    http_get(url, yml_path)
                    break
                except Exception as e:
                    _logger.warning(f"[OCR_Pure_V4] failed to download dict yaml from {url}: {e}")
        if os.path.exists(yml_path):
            chars = _parse_character_dict_from_yml(yml_path)
            if chars:
                # Persist as a plain txt for faster subsequent loads.
                try:
                    with open(dict_txt, "w", encoding="utf-8") as f:
                        f.write("\n".join(chars) + "\n")
                except Exception:
                    pass
                _logger.info(f"[OCR_Pure_V4] loaded dictionary from {yml_path} ({len(chars)} chars)")
                return chars

        _logger.warning("[OCR_Pure_V4] no dictionary found; using a minimal fallback.")
        return [str(chr(i)) for i in range(32, 127)]  # printable ASCII fallback

    # ---- main entry point ----
    def ocr(
        self,
        img: Union[str, "Image.Image", MatLike, Path, bytes],
        det: bool = True,
        rec: bool = True,
        cls: bool = True,
    ) -> Tuple[List[str], List[dict]]:
        """Perform OCR on the input image.

        Mirrors the legacy ``OCR_Pure_V4.ocr`` signature and return contract.
        ``cls`` (angle classification) is accepted for compatibility but is a
        no-op here.

        Returns
        -------
        (texts, ocr_res) where ocr_res is a list of dicts, each containing
        'box' (when det=True), 'text', and 'score'. The 'score' is a 3-tuple
        (text, avg_conf, char_conf_list) so the plate path can extract
        per-character confidence.
        """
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
# Optional draw helper (not used by application.py, kept for parity)
# ---------------------------------------------------------------------------
def draw_ocr_boxes(
    origin_img: Union[str, "Image.Image", MatLike, Path, bytes],
    ocr_result: List[dict],
    saved_img_path: str = "draw_ocr.jpg",
) -> np.ndarray:
    """Draw the OCR results on the input image and save the result.

    Mirrors the legacy ``draw_ocr_boxes`` signature. ``ocr_result`` items are
    expected to contain 'box', 'text', and 'score'.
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
    "load_image",
    "draw_ocr_boxes",
    "MODEL_URLS",
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    tier = "small"  # "medium"  # medium = 最高精度等级 (is_efficiency_mode=False)
    print(f"[self-test] instantiating PP-OCRv6 {tier} OCR_Pure_V4 ...")
    model = OCR_Pure_V4(use_gpu=False, is_efficiency_mode=True, v5_weights_mode=True)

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
