"""Optional YOLO ONNX fish-shadow detector using built-in `cv2.dnn` (zero extra dependencies).

Loads `resource/model/fishing/fish_n_640.onnx` (adapted from GPL-3.0 `mywen35-beep/XXB`;
see `THIRD_PARTY_NOTICES.md`) lazily and degrades gracefully to `[]` whenever the model file
is absent, disabled via `MAAPETIT_DISABLE_FISH_ONNX=1`, or `cv2.dnn` is unavailable.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading

import cv2
import numpy as np

from coastal_vision import FishShadow, PLAYER_SCREEN_CENTER, build_hud_mask

_INPUT_SIZE = 640
_FISH_CLASS_ID = 0
_DEFAULT_CONF = 0.38
_NMS_IOU = 0.45

_LOCK = threading.Lock()
_CACHED_PATH: str | None = None
_CACHED_NET: object | None = None
_LOAD_FAILED = False


def default_fish_model_path() -> Path:
    """Resolve `resource/model/fishing/fish_n_640.onnx` relative to `daily.runtime.RESOURCE` or repo root."""
    try:
        from daily.runtime import RESOURCE

        return Path(RESOURCE) / "model" / "fishing" / "fish_n_640.onnx"
    except Exception:
        return Path(__file__).resolve().parents[1] / "resource" / "model" / "fishing" / "fish_n_640.onnx"


def _load_net(model_path: Path | None = None):
    """Lazily load and cache the OpenCV DNN ONNX network (Unicode-path safe via byte buffer)."""
    global _CACHED_PATH, _CACHED_NET, _LOAD_FAILED
    if os.environ.get("MAAPETIT_DISABLE_FISH_ONNX", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    dnn = getattr(cv2, "dnn", None)
    if dnn is None or not hasattr(dnn, "readNetFromONNX"):
        return None
    path = default_fish_model_path() if model_path is None else Path(model_path)
    key = str(path)
    with _LOCK:
        if _CACHED_PATH == key:
            return None if _LOAD_FAILED else _CACHED_NET
        if not path.is_file():
            _CACHED_PATH = key
            _CACHED_NET = None
            _LOAD_FAILED = True
            return None
        try:
            raw = path.read_bytes()
            try:
                net = dnn.readNetFromONNX(raw)
            except (TypeError, cv2.error):
                net = dnn.readNetFromONNX(key)
            _CACHED_PATH = key
            _CACHED_NET = net
            _LOAD_FAILED = False
            return net
        except Exception:
            _CACHED_PATH = key
            _CACHED_NET = None
            _LOAD_FAILED = True
            return None


def is_fish_onnx_available(model_path: Path | None = None) -> bool:
    """Return True when the optional `fish_n_640.onnx` model is loaded and ready for inference."""
    return _load_net(model_path) is not None


def reset_fish_onnx_cache() -> None:
    """Clear cached ONNX network instance (primarily for unit tests)."""
    global _CACHED_PATH, _CACHED_NET, _LOAD_FAILED
    with _LOCK:
        _CACHED_PATH = None
        _CACHED_NET = None
        _LOAD_FAILED = False


def _decode_raw_detections(
    pred: np.ndarray,
    *,
    conf: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, float, float, float, float]]:
    """Decode YOLOv8/v11 raw `(1, 4+C, N)` or end2end `(1, N, 6)` output to `(x1, y1, x2, y2, score)`."""
    if pred is None or pred.ndim != 3 or pred.shape[0] < 1:
        return []
    boxes_xywh: list[list[float]] = []
    scores_list: list[float] = []
    # End-to-end NMS-baked output: (1, N, 6) = [x1, y1, x2, y2, score, cls]
    if pred.shape[2] == 6:
        rows = pred[0]
        keep = np.nonzero((rows[:, 4] >= conf) & (np.round(rows[:, 5]).astype(int) == _FISH_CLASS_ID))[0]
        out: list[tuple[float, float, float, float, float]] = []
        for idx in keep:
            x1, y1, x2, y2, sc, _ = rows[idx]
            ox1 = float(np.clip((x1 - pad_x) / scale, 0.0, frame_w - 1.0))
            oy1 = float(np.clip((y1 - pad_y) / scale, 0.0, frame_h - 1.0))
            ox2 = float(np.clip((x2 - pad_x) / scale, 0.0, frame_w - 1.0))
            oy2 = float(np.clip((y2 - pad_y) / scale, 0.0, frame_h - 1.0))
            if ox2 > ox1 and oy2 > oy1:
                out.append((ox1, oy1, ox2, oy2, float(sc)))
        return out

    # Standard Ultralytics output: (1, 4+C, N) or transposed (1, N, 4+C)
    table = pred[0].T if pred.shape[1] <= 16 and pred.shape[2] > pred.shape[1] else pred[0]
    if table.shape[1] < 5:
        return []
    cls_scores = table[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    best_scores = cls_scores[np.arange(table.shape[0]), cls_ids]
    keep = np.nonzero((best_scores >= conf) & (cls_ids == _FISH_CLASS_ID))[0]
    if keep.size == 0:
        return []
    for idx in keep:
        cx, cy, bw, bh = table[idx, :4]
        boxes_xywh.append([float(cx - bw * 0.5), float(cy - bh * 0.5), float(bw), float(bh)])
        scores_list.append(float(best_scores[idx]))

    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores_list, float(conf), float(_NMS_IOU))
    if len(indices) == 0:
        return []
    out = []
    for j in np.asarray(indices).reshape(-1):
        bx, by, bw, bh = boxes_xywh[int(j)]
        ox1 = float(np.clip((bx - pad_x) / scale, 0.0, frame_w - 1.0))
        oy1 = float(np.clip((by - pad_y) / scale, 0.0, frame_h - 1.0))
        ox2 = float(np.clip((bx + bw - pad_x) / scale, 0.0, frame_w - 1.0))
        oy2 = float(np.clip((by + bh - pad_y) / scale, 0.0, frame_h - 1.0))
        if ox2 > ox1 and oy2 > oy1:
            out.append((ox1, oy1, ox2, oy2, scores_list[int(j)]))
    return out


def detect_fish_onnx(
    bgr: np.ndarray,
    *,
    water_mask: np.ndarray | None = None,
    conf: float = _DEFAULT_CONF,
    min_y: int = 92,
    max_y: int = 585,
    margin_x: int = 32,
    water_pad_px: int = 15,
    min_box_water_ratio: float = 0.22,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    model_path: Path | None = None,
) -> list[FishShadow]:
    """Run optional YOLO fish detection constrained strictly to `water_mask` & non-HUD area."""
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.size == 0:
        return []
    net = _load_net(model_path)
    if net is None:
        return []

    h, w = bgr.shape[:2]
    if water_mask is not None and (getattr(water_mask, "ndim", 0) != 2 or water_mask.shape[:2] != (h, w)):
        raise ValueError(f"water_mask must be a 2D array with shape ({h}, {w}), got {getattr(water_mask, 'shape', None)}")
    scale = min(_INPUT_SIZE / float(w), _INPUT_SIZE / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    pad_x = (_INPUT_SIZE - nw) // 2
    pad_y = (_INPUT_SIZE - nh) // 2
    canvas = np.full((_INPUT_SIZE, _INPUT_SIZE, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (_INPUT_SIZE, _INPUT_SIZE), swapRB=True, crop=False)
    with _LOCK:
        try:
            net.setInput(blob)
            pred = net.forward()
        except Exception:
            return []

    raw_boxes = _decode_raw_detections(
        pred, conf=conf, scale=scale, pad_x=pad_x, pad_y=pad_y, frame_w=w, frame_h=h
    )
    if not raw_boxes:
        return []

    hud = build_hud_mask(h, w)
    near_water = None
    if water_mask is not None:
        k = max(3, int(water_pad_px) | 1)
        near_water = cv2.dilate(
            (water_mask > 0).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        ) > 0

    px0, py0 = player_xy
    results: list[FishShadow] = []
    for x1, y1, x2, y2, score in raw_boxes:
        bw = x2 - x1
        bh = y2 - y1
        if max(bw, bh) > 220.0 or (bw * bh) < 140.0:
            continue
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        if cy < min_y or cy >= max_y or cx < margin_x or cx >= (w - margin_x):
            continue
        icx, icy = int(np.clip(round(cx), 0, w - 1)), int(np.clip(round(cy), 0, h - 1))
        if hud[icy, icx] != 0:
            continue
        if water_mask is not None and near_water is not None:
            if not near_water[icy, icx]:
                continue
            bx0, by0 = max(0, int(x1)), max(0, int(y1))
            bx1, by1 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
            patch_w = water_mask[by0:by1, bx0:bx1]
            if patch_w.size == 0 or float(np.mean(patch_w > 0)) < min_box_water_ratio:
                continue
        area_est = max(60, int(round(bw * bh * 0.55)))
        results.append(
            FishShadow(
                cx=cx,
                cy=cy,
                area_px=area_est,
                peak_contrast=round(score * 100.0, 2),
                box=(int(x1), int(y1), max(1, int(round(bw))), max(1, int(round(bh)))),
                dist_to_player=float(np.hypot(cx - px0, cy - py0)),
                is_gold=False,
            )
        )
    return results


def merge_fish_shadows(
    primary: list[FishShadow],
    extra: list[FishShadow],
    *,
    dist_px: float = 42.0,
) -> list[FishShadow]:
    """Merge supplementary fish detections without duplicating or stripping gold flags."""
    merged = list(primary)
    for cand in extra:
        if any(float(np.hypot(ex.cx - cand.cx, ex.cy - cand.cy)) <= dist_px for ex in merged):
            continue
        merged.append(cand)
    return merged
