"""Creative media asset resolution, image cropping, and PyAV/OpenCV video frame extraction."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class ExtractedVisual:
    """Single image or video frame prepared for multimodal vision inspection."""

    label: str
    mime_type: str
    image_bytes: bytes
    width: int
    height: int
    timestamp_ms: int | None = None
    source_path: str = ""

    def to_base64(self) -> str:
        """Encode image bytes as standard base64 string."""
        return base64.b64encode(self.image_bytes).decode("ascii")


@dataclass
class MediaInspectionPayload:
    """Structured creative media payload + technical metadata for one ad or asset."""

    ad_id: str | None
    media_type: str  # "none" | "image" | "carousel" | "video" | "missing" | "error"
    source_paths: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    visuals: list[ExtractedVisual] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class MediaInspector:
    """Resolve local media files referenced by ads.sqlite and extract vision-ready frames."""

    def __init__(self, dataset_dir: Path, max_dimension: int = 768) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.max_dimension = max_dimension

    def parse_media_paths(self, raw_media_path: str | None) -> list[str]:
        """Split newline-delimited carousel paths cleanly."""
        if not raw_media_path or not str(raw_media_path).strip():
            return []
        return [line.strip() for line in str(raw_media_path).splitlines() if line.strip()]

    def resolve_safe_path(self, rel_path: str) -> Path | None:
        """Resolve a relative dataset media path safely inside dataset_dir."""
        cleaned = rel_path.replace("\\", "/").lstrip("/")
        candidate = (self.dataset_dir / cleaned).resolve()
        try:
            candidate.relative_to(self.dataset_dir)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def inspect_ad_media(
        self,
        ad_id: str | None,
        raw_media_path: str | None,
        segment_windows_ms: list[tuple[int, int]] | None = None,
        top_crop_pct: float | None = None,
        max_video_frames: int = 10,
    ) -> MediaInspectionPayload:
        """Load image(s) or extract timestamped frames from video for vision inspection."""
        rel_paths = self.parse_media_paths(raw_media_path)
        if not rel_paths:
            return MediaInspectionPayload(ad_id=ad_id, media_type="none", source_paths=[], metadata={"text_only": True})

        if len(rel_paths) > 1:
            return self._load_carousel(ad_id, rel_paths, top_crop_pct=top_crop_pct)

        rel = rel_paths[0]
        resolved = self.resolve_safe_path(rel)
        if resolved is None:
            return MediaInspectionPayload(
                ad_id=ad_id,
                media_type="missing",
                source_paths=[rel],
                warnings=[f"Media file not found or unsafe path: {rel}"],
            )

        suffix = resolved.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
            return self._load_single_image(ad_id, rel, resolved, top_crop_pct=top_crop_pct)
        if suffix in {".mp4", ".mov", ".m4v", ".webm"}:
            return self._load_video(
                ad_id,
                rel,
                resolved,
                segment_windows_ms=segment_windows_ms,
                max_video_frames=max_video_frames,
            )
        return MediaInspectionPayload(
            ad_id=ad_id,
            media_type="error",
            source_paths=[rel],
            warnings=[f"Unsupported media file extension: {suffix}"],
        )

    def _encode_pil(self, img: Image.Image) -> tuple[bytes, int, int]:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > self.max_dimension:
            scale = self.max_dimension / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), rgb.width, rgb.height

    def _load_single_image(
        self,
        ad_id: str | None,
        rel: str,
        path: Path,
        top_crop_pct: float | None = None,
    ) -> MediaInspectionPayload:
        try:
            with Image.open(path) as img:
                orig_w, orig_h = img.size
                raw_bytes, w, h = self._encode_pil(img)
                visuals = [
                    ExtractedVisual(
                        label=f"full image ({orig_w}x{orig_h})",
                        mime_type="image/jpeg",
                        image_bytes=raw_bytes,
                        width=w,
                        height=h,
                        source_path=rel,
                    )
                ]
                meta: dict[str, Any] = {"original_width": orig_w, "original_height": orig_h}
                if top_crop_pct is not None and 0 < top_crop_pct < 100:
                    crop_h = max(1, int(round(orig_h * (top_crop_pct / 100.0))))
                    cropped = img.crop((0, 0, orig_w, crop_h))
                    c_bytes, cw, ch = self._encode_pil(cropped)
                    visuals.append(
                        ExtractedVisual(
                            label=f"top {top_crop_pct:g}% crop (0..{crop_h}px of {orig_h}px)",
                            mime_type="image/jpeg",
                            image_bytes=c_bytes,
                            width=cw,
                            height=ch,
                            source_path=rel,
                        )
                    )
                    meta["top_crop_pct"] = top_crop_pct
                    meta["crop_height_px"] = crop_h
                return MediaInspectionPayload(
                    ad_id=ad_id,
                    media_type="image",
                    source_paths=[rel],
                    metadata=meta,
                    visuals=visuals,
                )
        except Exception as exc:
            return MediaInspectionPayload(
                ad_id=ad_id,
                media_type="error",
                source_paths=[rel],
                warnings=[f"Failed to read image {rel}: {exc}"],
            )

    def _load_carousel(
        self,
        ad_id: str | None,
        rel_paths: list[str],
        top_crop_pct: float | None = None,
    ) -> MediaInspectionPayload:
        visuals: list[ExtractedVisual] = []
        warnings: list[str] = []
        card_dims: list[dict[str, Any]] = []
        for idx, rel in enumerate(rel_paths, start=1):
            resolved = self.resolve_safe_path(rel)
            if resolved is None:
                warnings.append(f"Missing carousel card {idx}: {rel}")
                continue
            single = self._load_single_image(ad_id, rel, resolved, top_crop_pct=top_crop_pct)
            warnings.extend(single.warnings)
            for vis in single.visuals:
                visuals.append(
                    ExtractedVisual(
                        label=f"card {idx}/{len(rel_paths)}: {vis.label}",
                        mime_type=vis.mime_type,
                        image_bytes=vis.image_bytes,
                        width=vis.width,
                        height=vis.height,
                        source_path=vis.source_path,
                    )
                )
            if single.metadata:
                card_dims.append({"card_index": idx, "path": rel, **single.metadata})
        return MediaInspectionPayload(
            ad_id=ad_id,
            media_type="carousel",
            source_paths=rel_paths,
            metadata={"card_count": len(rel_paths), "cards": card_dims},
            visuals=visuals,
            warnings=warnings,
        )

    def _load_video(
        self,
        ad_id: str | None,
        rel: str,
        path: Path,
        segment_windows_ms: list[tuple[int, int]] | None = None,
        max_video_frames: int = 10,
    ) -> MediaInspectionPayload:
        try:
            with av.open(str(path)) as container:
                vstreams = [s for s in container.streams if s.type == "video"]
                astreams = [s for s in container.streams if s.type == "audio"]
                if not vstreams:
                    return MediaInspectionPayload(
                        ad_id=ad_id,
                        media_type="error",
                        source_paths=[rel],
                        warnings=[f"No video stream found in {rel}"],
                    )
                vs = vstreams[0]
                duration_sec = float(container.duration / av.time_base) if container.duration else 0.0
                if duration_sec <= 0 and vs.duration and vs.time_base:
                    duration_sec = float(vs.duration * vs.time_base)
                duration_ms = max(1, int(round(duration_sec * 1000)))
                fps = float(vs.average_rate) if vs.average_rate else 0.0

                audio_info = self._inspect_audio_stream(container, astreams[0]) if astreams else {"has_audio_stream": False, "is_audible": False}
                target_ms = self._choose_sample_timestamps_ms(
                    duration_ms=duration_ms,
                    segment_windows_ms=segment_windows_ms,
                    max_frames=max_video_frames,
                )
                frames = self._extract_frames_at_timestamps(container, vs, target_ms, rel)
                meta = {
                    "duration_sec": round(duration_sec, 3),
                    "duration_ms": duration_ms,
                    "width": vs.width,
                    "height": vs.height,
                    "fps": round(fps, 2),
                    **audio_info,
                    "sampled_timestamps_ms": [f.timestamp_ms for f in frames],
                }
                return MediaInspectionPayload(
                    ad_id=ad_id,
                    media_type="video",
                    source_paths=[rel],
                    metadata=meta,
                    visuals=frames,
                )
        except Exception as exc:
            return MediaInspectionPayload(
                ad_id=ad_id,
                media_type="error",
                source_paths=[rel],
                warnings=[f"Failed to decode video {rel}: {exc}"],
            )

    def _inspect_audio_stream(self, container: av.container.InputContainer, astream: Any) -> dict[str, Any]:
        """Sample audio frames to detect whether an audio track contains real sound or silence."""
        max_abs = 0.0
        decoded_frames = 0
        try:
            container.seek(0)
            for packet in container.demux(astream):
                for frame in packet.decode():
                    arr = frame.to_ndarray()
                    peak = float(abs(arr).max()) if arr.size else 0.0
                    if peak > max_abs:
                        max_abs = peak
                    decoded_frames += 1
                    if decoded_frames >= 30:
                        break
                if decoded_frames >= 30:
                    break
        except Exception:
            pass
        return {
            "has_audio_stream": True,
            "audio_peak_amplitude": round(max_abs, 5),
            "is_audible": max_abs > 1e-4,
        }

    def _choose_sample_timestamps_ms(
        self,
        duration_ms: int,
        segment_windows_ms: list[tuple[int, int]] | None,
        max_frames: int,
    ) -> list[int]:
        """Select keyframe timestamps covering opening seconds, segment midpoints/bounds, and tail."""
        points: set[int] = {200, min(1000, max(0, duration_ms - 100)), max(0, duration_ms - 300)}
        if segment_windows_ms:
            for start_ms, end_ms in segment_windows_ms:
                s = max(0, min(start_ms, duration_ms - 50))
                e = max(s, min(end_ms, duration_ms - 50))
                points.add(s + min(200, (e - s) // 3))
                points.add((s + e) // 2)
                if e - s >= 1500:
                    points.add(max(s, e - 250))

        # Fill remaining budget across video timeline evenly.
        step_count = max(4, max_frames)
        for i in range(step_count):
            t = int(round((i + 0.5) * duration_ms / step_count))
            points.add(max(0, min(t, duration_ms - 50)))

        sorted_pts = sorted(points)
        if len(sorted_pts) <= max_frames:
            return sorted_pts
        # Keep evenly subsampled subset preserving earliest and segment anchors.
        indices = [int(round(i * (len(sorted_pts) - 1) / (max_frames - 1))) for i in range(max_frames)]
        return [sorted_pts[i] for i in dict.fromkeys(indices)]

    def _extract_frames_at_timestamps(
        self,
        container: av.container.InputContainer,
        vstream: Any,
        target_ms: list[int],
        rel_path: str,
    ) -> list[ExtractedVisual]:
        """Decode video sequentially once and capture nearest frame to each requested millisecond."""
        container.seek(0)
        decoded: list[tuple[int, Image.Image]] = []
        target_idx = 0
        last_img: tuple[int, Image.Image] | None = None

        for frame in container.decode(vstream):
            if frame.pts is None or vstream.time_base is None:
                continue
            t_ms = int(round(float(frame.pts * vstream.time_base) * 1000))
            pil_img = frame.to_image()
            last_img = (t_ms, pil_img)
            while target_idx < len(target_ms) and t_ms >= target_ms[target_idx]:
                decoded.append((target_ms[target_idx], self._stamp_timestamp(pil_img, t_ms)))
                target_idx += 1
            if target_idx >= len(target_ms):
                break

        if last_img is not None:
            while target_idx < len(target_ms):
                decoded.append((target_ms[target_idx], self._stamp_timestamp(last_img[1], last_img[0])))
                target_idx += 1

        visuals: list[ExtractedVisual] = []
        for t_ms, img in decoded:
            raw_bytes, w, h = self._encode_pil(img)
            sec = t_ms / 1000.0
            visuals.append(
                ExtractedVisual(
                    label=f"t={sec:.2f}s ({t_ms}ms)",
                    mime_type="image/jpeg",
                    image_bytes=raw_bytes,
                    width=w,
                    height=h,
                    timestamp_ms=t_ms,
                    source_path=rel_path,
                )
            )
        return visuals

    def _stamp_timestamp(self, img: Image.Image, timestamp_ms: int) -> Image.Image:
        """Render a crisp top-left timestamp badge so vision models read exact frame timing."""
        copy = img.copy().convert("RGB")
        draw = ImageDraw.Draw(copy)
        badge = f" {timestamp_ms / 1000.0:05.2f}s "
        draw.rectangle([(4, 4), (78, 22)], fill=(0, 0, 0))
        draw.text((8, 6), badge, fill=(255, 255, 255))
        return copy
