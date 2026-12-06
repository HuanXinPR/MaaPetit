"""100% 本地难例帧自动采集器（零网络、零遥测，支持 2 GB 滚动 LRU 清理）。

默认保存路径：`ROOT / "debug" / "fish_dataset" / YYYYMMDD / <reason>_<ts>.jpg`。
触发点（由调用方按需调用）：
  - ``nofish30``：连续 >= 30s 未确认鱼影，每 10s 采集 1 帧；
  - ``verify_fail``：多视角二次确认失败（``verified_fish is None``），默认 2s 冷却；
  - ``hit_cast``：实心圆命中抛竿（``aim_res.status == "hit_cast"``），用于沉淀正样本。
"""

from __future__ import annotations

import datetime as _dt
import re
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

DEFAULT_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB rolling cap
NOFISH_TRIGGER_S = 30.0
DEFAULT_COOLDOWNS: dict[str, float] = {
    "nofish30": 10.0,
    "verify_fail": 2.0,
    "hit_cast": 0.0,
}
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_RESCAN_INTERVAL = 20


def _default_dataset_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "debug" / "fish_dataset"


def _sanitize_token(text: str, *, max_len: int = 32) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(text or "")).strip("_")
    return cleaned[:max_len]


class HardFrameCollector:
    """将巡海钓鱼难例/正样本帧写入本地滚动目录，任何 I/O 异常均安全降级。"""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        enabled: bool = True,
        jpeg_quality: int = 88,
        cooldowns: dict[str, float] | None = None,
        now_fn: Callable[[], float] | None = None,
        wall_dt_fn: Callable[[], _dt.datetime] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else _default_dataset_dir()
        self.max_bytes = max(0, int(max_bytes))
        self.enabled = bool(enabled)
        self.jpeg_quality = int(max(50, min(98, jpeg_quality)))
        self.cooldowns = dict(DEFAULT_COOLDOWNS)
        if cooldowns:
            for key, val in cooldowns.items():
                self.cooldowns[str(key)] = max(0.0, float(val))
        self._now_fn = now_fn or time.monotonic
        self._wall_dt_fn = wall_dt_fn or _dt.datetime.now
        self._last_saved_at: dict[str, float] = {}
        self._approx_bytes: int | None = None
        self._writes_since_scan = 0
        self._seq = 0
        self.saved_count = 0

    def maybe_save_nofish(
        self,
        frame: np.ndarray | None,
        *,
        no_fish_elapsed_s: float,
        now: float | None = None,
        meta: str = "",
    ) -> Path | None:
        """连续无鱼 >= 30s 时按 10s 冷却落盘一帧。"""
        if float(no_fish_elapsed_s) < NOFISH_TRIGGER_S:
            return None
        return self.maybe_save(frame, "nofish30", now=now, meta=meta)

    def maybe_save(
        self,
        frame: np.ndarray | None,
        reason: str,
        *,
        now: float | None = None,
        meta: str = "",
    ) -> Path | None:
        """按原因冷却保存一帧 JPEG，并在超限时触发最旧文件 LRU 驱逐。"""
        if not self.enabled or self.max_bytes <= 0:
            return None
        if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
            return None
        if frame.shape[2] < 3:
            return None

        ts_mono = float(self._now_fn() if now is None else now)
        cd = self.cooldowns.get(reason, 0.0)
        prev = self._last_saved_at.get(reason)
        if prev is not None and cd > 0.0 and (ts_mono - prev) < cd:
            return None

        safe_reason = _sanitize_token(reason, max_len=24) or "frame"
        safe_meta = _sanitize_token(meta, max_len=36)
        suffix = f"_{safe_meta}" if safe_meta else ""

        try:
            ok, encoded = cv2.imencode(
                ".jpg",
                frame[:, :, :3],
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok or encoded is None or encoded.size == 0:
                return None
            payload = encoded.tobytes()

            dt = self._wall_dt_fn()
            day_dir = self.base_dir / dt.strftime("%Y%m%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            self._seq = (self._seq + 1) % 10000
            ms = dt.microsecond // 1000
            fname = f"{safe_reason}_{dt.strftime('%H%M%S')}_{ms:03d}_{self._seq:04d}{suffix}.jpg"
            out_path = day_dir / fname
            out_path.write_bytes(payload)
        except (OSError, cv2.error, ValueError):
            return None

        self._last_saved_at[reason] = ts_mono
        self.saved_count += 1
        self._writes_since_scan += 1
        if self._approx_bytes is None:
            self.enforce_budget(keep_path=out_path)
        else:
            self._approx_bytes += len(payload)
            if self._approx_bytes > self.max_bytes or self._writes_since_scan >= _RESCAN_INTERVAL:
                self.enforce_budget(keep_path=out_path)
        return out_path

    def enforce_budget(self, *, keep_path: Path | None = None) -> int:
        """扫描目录并按 mtime 从最旧开始删除 JPEG，直到总大小 <= ``max_bytes``。"""
        self._writes_since_scan = 0
        if not self.base_dir.exists():
            self._approx_bytes = 0
            return 0

        entries: list[tuple[int, str, int, Path]] = []
        total = 0
        try:
            for p in self.base_dir.rglob("*.jpg"):
                try:
                    st = p.stat()
                except OSError:
                    continue
                if not p.is_file():
                    continue
                total += st.st_size
                entries.append((st.st_mtime_ns, p.name, st.st_size, p))
        except OSError:
            return 0

        removed = 0
        keep_resolved: Path | None = None
        if keep_path is not None:
            try:
                keep_resolved = keep_path.resolve()
            except OSError:
                keep_resolved = keep_path

        if total > self.max_bytes:
            entries.sort(key=lambda item: (item[0], item[1]))
            touched_dirs: set[Path] = set()
            for _, _, size, p in entries:
                if total <= self.max_bytes:
                    break
                if keep_resolved is not None:
                    try:
                        if p.resolve() == keep_resolved:
                            continue
                    except OSError:
                        pass
                try:
                    p.unlink()
                except OSError:
                    continue
                total -= size
                removed += 1
                if p.parent != self.base_dir:
                    touched_dirs.add(p.parent)

            for d in touched_dirs:
                try:
                    if d.exists() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass

        self._approx_bytes = max(0, total)
        return removed
