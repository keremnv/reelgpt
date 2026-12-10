"""Reusable offline video ingestion pipeline: FFmpeg + multilingual ASR + OCR + faithful deduplication."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reelgpt.run import digest, write_json

WHISPER_MODEL = "openai/whisper-small"
WHISPER_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
RAPIDOCR_VERSION = "1.4.4"

# Known Whisper silence hallucination phrases observed on quiet or music-only clips.
_SILENCE_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching",
    "thank you for watching.",
    "you",
    "you.",
    "bye",
    "bye.",
    "subscribe",
    "music",
    "[music]",
    "(music)",
    "applause",
    "[applause]",
    "mbc news",
    "amara.org",
    "subtitles by the amara.org community",
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TIMECODE_ONLY_RE = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?\s*$")
_SUBTITLE_TIMESTAMP = r"(?:(\d+):)?(\d{2}):(\d{2})[,.](\d{3})"
_SUBTITLE_TIME_RE = re.compile(rf"^{_SUBTITLE_TIMESTAMP}\s*-->\s*{_SUBTITLE_TIMESTAMP}(?:\s|$)")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def has_meaningful_content(text: str) -> bool:
    """Return True if text has any letter, digit, emoji/symbol, or expressive punctuation."""
    stripped = text.strip()
    if not stripped:
        return False
    for ch in stripped:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or cat == "So" or ch in ("?", "!"):
            return True
    return False


def normalize_for_match(text: str) -> str:
    """Normalize text for deduplication matching while keeping original wording/emoji intact."""
    cleaned = unicodedata.normalize("NFKC", text).casefold()
    words = _WORD_RE.findall(cleaned)
    if words:
        return " ".join(words)
    # Preserve emoji / expressive punctuation tokens so emoji-only captions match accurately.
    compact = _WS_RE.sub(" ", cleaned).strip()
    return compact if has_meaningful_content(compact) else ""


def token_set(text: str) -> set[str]:
    norm = normalize_for_match(text)
    return set(norm.split()) if norm else set()


def text_overlap_ratio(a: str, b: str) -> float:
    """Return containment overlap |A∩B| / min(|A|, |B|) on normalized tokens."""
    ta, tb = token_set(a), token_set(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def token_jaccard(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def clean_caption_html(raw: str | None, filename_stem: str = "") -> str:
    """Strip HTML markup from creator captions while faithfully preserving single words, slang, emoji, and punctuation."""
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n", text, flags=re.IGNORECASE)
    text = _TAG_RE.sub(" ", text)
    lines = [_WS_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    # Strip boilerplate metadata language prefix ("English:") only when present as a prefix.
    text = re.sub(r"^(?:english|español|français|deutsch)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    if not has_meaningful_content(text):
        return ""
    norm = normalize_for_match(text)
    if filename_stem and norm and norm == normalize_for_match(filename_stem):
        return ""
    return text


def parse_srt_or_vtt(content: str) -> list[dict[str, Any]]:
    """Parse SRT or WebVTT subtitle text into timestamped cues."""
    cues: list[dict[str, Any]] = []
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = None
        time_idx = -1
        for i, line in enumerate(lines):
            m = _SUBTITLE_TIME_RE.match(line)
            if m:
                match = m
                time_idx = i
                break
        if match is None:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(group or 0) for group in match.groups())
        start = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        raw_text = " ".join(lines[time_idx + 1 :])
        clean = _WS_RE.sub(" ", _TAG_RE.sub(" ", html.unescape(raw_text))).strip()
        if clean:
            cues.append({"start_s": round(start, 3), "end_s": round(end, 3), "text": clean})
    return deduplicate_sequential_cues(cues)


def deduplicate_sequential_cues(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse rolling/overlapping subtitle lines without erasing genuine repeated utterances separated in time."""
    deduped: list[dict[str, Any]] = []
    for cue in cues:
        norm = normalize_for_match(cue["text"])
        if not norm:
            continue
        if deduped:
            prev = deduped[-1]
            prev_norm = normalize_for_match(prev["text"])
            # Only collapse exact duplicates if immediately adjacent/overlapping (<= 0.5s gap).
            gap = (cue.get("start_s") or 0.0) - (prev.get("end_s") or 0.0)
            if norm == prev_norm and gap <= 0.5:
                prev["end_s"] = max(prev["end_s"], cue["end_s"])
                continue
            if norm.startswith(prev_norm + " ") and gap <= 0.5:
                prev["text"] = cue["text"]
                prev["end_s"] = max(prev["end_s"], cue["end_s"])
                continue
            if gap <= 0.5:
                trimmed = _trim_word_overlap(prev["text"], cue["text"])
                if not normalize_for_match(trimmed):
                    prev["end_s"] = max(prev["end_s"], cue["end_s"])
                    continue
                cue = {**cue, "text": trimmed}
        deduped.append(dict(cue))
    return deduped


def _trim_word_overlap(prev_text: str, next_text: str, max_overlap: int = 12) -> str:
    """Trim longest overlapping suffix of prev_text from prefix of next_text."""
    prev_words = prev_text.split()
    next_words = next_text.split()
    if not prev_words or not next_words:
        return next_text
    prev_norm = [normalize_for_match(w) for w in prev_words]
    next_norm = [normalize_for_match(w) for w in next_words]
    limit = min(max_overlap, len(prev_norm), len(next_norm))
    best = 0
    for k in range(limit, 0, -1):
        if prev_norm[-k:] == next_norm[:k] and any(prev_norm[-k:]):
            best = k
            break
    return " ".join(next_words[best:]).strip()


def _is_runaway_whisper_loop(text: str) -> bool:
    """Reject extreme token repetition and long character runs in a decoded token."""
    norm = normalize_for_match(text)
    words = norm.split()
    if not words:
        return True
    unique_words = len(set(words))
    if len(words) >= 8 and unique_words == 1:
        return True
    if len(words) >= 12 and unique_words <= 2:
        return True
    # Detect runaway consecutive n-gram loops even after a brief non-repeating prefix.
    for n, min_repeats in ((1, 8), (2, 6), (3, 5), (4, 4)):
        if len(words) < n * min_repeats:
            continue
        for start in range(len(words) - n * min_repeats + 1):
            gram = words[start : start + n]
            repeats = 1
            pos = start + n
            while pos + n <= len(words) and words[pos : pos + n] == gram:
                repeats += 1
                pos += n
                if repeats >= min_repeats:
                    return True
    # Measure local repetition. Ordinary prose reuses a small alphabet as it grows.
    # Token matching can discard combining marks before this check (for example, Khmer Coeng).
    raw_words = unicodedata.normalize("NFKC", text).split()
    return any(re.search(r"(.)\1{11,}", word) for word in (*words, *raw_words))


def deduplicate_asr_segments(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate overlapping Whisper chunk boundaries while preserving genuine repeated speech."""
    kept: list[dict[str, Any]] = []
    suppressed = 0
    for seg in segments:
        text = _WS_RE.sub(" ", seg.get("text", "")).strip()
        norm = normalize_for_match(text)
        if not norm or _is_runaway_whisper_loop(text):
            suppressed += 1
            continue
        if kept:
            prev = kept[-1]
            prev_norm = normalize_for_match(prev["text"])
            # Only trim chunk-overlap boundaries when segments actually overlap in time!
            overlaps_time = (seg.get("start_s") or 0.0) < (prev.get("end_s") or 0.0) + 0.25
            if overlaps_time:
                if norm == prev_norm:
                    prev["end_s"] = max(prev.get("end_s") or 0.0, seg.get("end_s") or 0.0)
                    suppressed += 1
                    continue
                trimmed = _trim_word_overlap(prev["text"], text)
                if not normalize_for_match(trimmed):
                    suppressed += 1
                    continue
                seg = {**seg, "text": trimmed}
            else:
                seg = {**seg, "text": text}
        else:
            seg = {**seg, "text": text}
        kept.append(seg)
    return kept, suppressed


def _windows_overlap(a_start: float, a_end: float, b_start: float, b_end: float, pad_s: float = 2.0) -> bool:
    return (a_start - pad_s) <= b_end and (b_start - pad_s) <= a_end


def deduplicate_subtitles_and_asr(
    subtitles: list[dict[str, Any]],
    asr_segments: list[dict[str, Any]],
    overlap_threshold: float = 0.70,
    time_pad_s: float = 2.5,
) -> dict[str, Any]:
    """Merge subtitle cues and ASR segments using time-aware overlap deduplication.

    Retains non-overlapping spoken ASR segments even when partial subtitles exist.
    """
    sub_text = " ".join(c["text"] for c in subtitles).strip()
    asr_text = " ".join(s["text"] for s in asr_segments).strip()
    if not subtitles:
        return {
            "primary_source": "asr" if asr_segments else "none",
            "segments": [{**s, "track": "asr"} for s in asr_segments],
            "suppressed_asr_count": 0,
            "overlap_ratio": 0.0,
            "combined_text": asr_text,
        }
    if not asr_segments:
        return {
            "primary_source": "subtitles",
            "segments": [{**c, "track": "subtitle"} for c in subtitles],
            "suppressed_asr_count": 0,
            "overlap_ratio": 0.0,
            "combined_text": sub_text,
        }
    global_overlap = text_overlap_ratio(sub_text, asr_text)
    extra_asr: list[dict[str, Any]] = []
    suppressed = 0
    for seg in asr_segments:
        s0, s1 = float(seg.get("start_s") or 0.0), float(seg.get("end_s") or 0.0)
        # Check subtitles overlapping this ASR time window first; fall back to global containment if timestamps are unset.
        nearby_subs = [
            cue for cue in subtitles
            if _windows_overlap(s0, s1, float(cue.get("start_s") or 0.0), float(cue.get("end_s") or 0.0), pad_s=time_pad_s)
        ]
        nearby_text = " ".join(c["text"] for c in nearby_subs)
        is_covered = (
            (nearby_text and text_overlap_ratio(seg["text"], nearby_text) >= overlap_threshold)
            or (global_overlap >= 0.85 and text_overlap_ratio(seg["text"], sub_text) >= overlap_threshold)
        )
        if is_covered:
            suppressed += 1
        else:
            extra_asr.append(seg)
    merged = sorted(
        [{**c, "track": "subtitle"} for c in subtitles] + [{**s, "track": "asr"} for s in extra_asr],
        key=lambda item: (item.get("start_s") or 0.0, 0 if item["track"] == "subtitle" else 1),
    )
    return {
        "primary_source": "subtitles+asr" if extra_asr else "subtitles",
        "segments": merged,
        "suppressed_asr_count": suppressed,
        "overlap_ratio": round(global_overlap, 4),
        "combined_text": " ".join(item["text"] for item in merged).strip(),
    }


def _is_valid_ocr_text(text: str) -> bool:
    """Keep brief genuine on-screen text ('W', 'L', 'POV', '10/10', '#1', emoji) while filtering bare timecodes."""
    stripped = text.strip()
    if not stripped or _TIMECODE_ONLY_RE.match(stripped):
        return False
    return has_meaningful_content(stripped)


def deduplicate_ocr_observations(
    raw_observations: list[dict[str, Any]],
    total_frames: int,
    speech_segments: list[dict[str, Any]] | None = None,
    speech_text: str = "",
    min_confidence: float = 0.55,
    persistent_frame_fraction: float = 0.4,
    similarity_threshold: float = 0.85,
) -> dict[str, Any]:
    """Deduplicate persistent OCR overlays and time-aligned burned-in subtitle echoes while keeping brief text."""
    filtered = [
        obs for obs in raw_observations
        if (obs.get("confidence") is None or obs["confidence"] >= min_confidence)
        and _is_valid_ocr_text(obs.get("text", ""))
    ]
    groups: list[dict[str, Any]] = []
    suppressed_duplicates = 0
    suppressed_speech_echoes = 0

    for obs in sorted(filtered, key=lambda r: (r.get("frame_index", 0), r.get("timestamp_s", 0.0))):
        text = _WS_RE.sub(" ", obs["text"]).strip()
        norm = normalize_for_match(text)
        if not norm:
            continue
        ts = float(obs.get("timestamp_s") or 0.0)
        # Drop burned-in subtitle echoes using time-aligned speech when available, else global speech text.
        if len(norm.split()) >= 2:
            if speech_segments:
                nearby_speech = " ".join(
                    seg["text"] for seg in speech_segments
                    if _windows_overlap(ts, ts, float(seg.get("start_s") or 0.0), float(seg.get("end_s") or 0.0), pad_s=3.0)
                )
                if nearby_speech and text_overlap_ratio(text, nearby_speech) >= 0.80:
                    suppressed_speech_echoes += 1
                    continue
            elif speech_text and text_overlap_ratio(text, speech_text) >= 0.80:
                suppressed_speech_echoes += 1
                continue

        matched = None
        for group in groups:
            if norm == group["norm"] or token_jaccard(text, group["text"]) >= similarity_threshold:
                matched = group
                break
        if matched is not None:
            suppressed_duplicates += 1
            matched["frames"].add(obs.get("frame_index", 0))
            matched["last_seen_s"] = max(matched["last_seen_s"], ts)
            if obs.get("confidence") is not None:
                matched["confidences"].append(float(obs["confidence"]))
            if len(text) > len(matched["text"]):
                matched["text"] = text
                matched["norm"] = norm
        else:
            groups.append({
                "text": text,
                "norm": norm,
                "first_seen_s": ts,
                "last_seen_s": ts,
                "frames": {obs.get("frame_index", 0)},
                "confidences": [float(obs["confidence"])] if obs.get("confidence") is not None else [],
            })

    denom = max(1, total_frames)
    items: list[dict[str, Any]] = []
    persistent_count = 0
    for g in sorted(groups, key=lambda x: x["first_seen_s"]):
        frame_count = len(g["frames"])
        is_persistent = frame_count >= 2 and (frame_count / denom >= persistent_frame_fraction or frame_count >= 3)
        if is_persistent:
            persistent_count += 1
        items.append({
            "text": g["text"],
            "first_seen_s": round(g["first_seen_s"], 3),
            "last_seen_s": round(g["last_seen_s"], 3),
            "frame_count": frame_count,
            "persistence": "persistent_overlay" if is_persistent else "transient",
            "mean_confidence": round(sum(g["confidences"]) / len(g["confidences"]), 4) if g["confidences"] else None,
        })
    return {
        "items": items,
        "raw_count": len(raw_observations),
        "kept_count": len(items),
        "persistent_overlay_count": persistent_count,
        "suppressed_duplicate_count": suppressed_duplicates,
        "suppressed_speech_echo_count": suppressed_speech_echoes,
        "combined_text": "\n".join(item["text"] for item in items).strip(),
    }


def select_training_observations(
    caption: str,
    speech_segments: list[dict[str, Any]],
    ocr_items: list[dict[str, Any]],
    *,
    legacy_containment: bool = False,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Select shared observations, retaining historical containment for archived studies."""
    seen_texts: list[str] = []

    def is_redundant(text: str) -> bool:
        cleaned = text.strip()
        if not cleaned or not has_meaningful_content(cleaned):
            return True
        # Only suppress near-exact cross-channel redundancy (>= 0.85 containment on >= 2 tokens, or exact norm match).
        norm = normalize_for_match(cleaned)
        candidate = set(norm.split())
        for prior in seen_texts:
            if norm and norm == normalize_for_match(prior):
                return True
            if len(norm.split()) < 2:
                continue
            coverage = (text_overlap_ratio(cleaned, prior) if legacy_containment
                        else len(candidate & token_set(prior)) / len(candidate))
            if coverage >= 0.85:
                return True
        return False

    cap_clean = caption.strip()
    if cap_clean and has_meaningful_content(cap_clean):
        seen_texts.append(cap_clean)
    else:
        cap_clean = ""

    kept_speech: list[dict[str, Any]] = []
    speech_joined_raw = " ".join(seg["text"].strip() for seg in speech_segments if seg.get("text", "").strip()).strip()
    if speech_joined_raw and not is_redundant(speech_joined_raw):
        seen_texts.append(speech_joined_raw)
        kept_speech = [seg for seg in speech_segments if seg.get("text", "").strip()]

    kept_ocr: list[dict[str, Any]] = []
    for item in ocr_items:
        txt = item["text"].strip()
        if txt and not is_redundant(txt):
            kept_ocr.append(item)
            seen_texts.append(txt)
    return cap_clean, kept_speech, kept_ocr


def format_training_representations(
    caption: str,
    speech_segments: list[dict[str, Any]],
    ocr_items: list[dict[str, Any]],
    *,
    legacy_containment: bool = False,
) -> dict[str, Any]:
    """Build the concat, labelled and temporal representations."""
    cap_clean, kept_speech, kept_ocr = select_training_observations(
        caption, speech_segments, ocr_items, legacy_containment=legacy_containment,
    )
    parts = [(kind, text) for kind, text in (
        ("caption", cap_clean),
        ("speech", " ".join(seg["text"].strip() for seg in kept_speech)),
        ("ocr", "\n".join(item["text"].strip() for item in kept_ocr)),
    ) if text]

    if not parts:
        return {
            "status": "textless",
            "has_text": False,
            "training_text": None,
            "representations": {"concat": None, "labelled": None, "temporal": None},
            "included_channels": [],
            "content_sha256": None,
        }

    concat_text = "\n\n".join(text for _, text in parts)

    label_map = {"caption": "[Caption]", "speech": "[Speech]", "ocr": "[On-screen text]"}
    labelled_text = "\n\n".join(f"{label_map[kind]}\n{text}" for kind, text in parts)

    timeline: list[tuple[float, int, str, str]] = []
    for seg in kept_speech:
        timeline.append((float(seg.get("start_s") or 0.0), 0, "speech", seg["text"].strip()))
    for item in kept_ocr:
        timeline.append((float(item.get("first_seen_s") or 0.0), 1, "ocr", item["text"].strip()))
    timeline.sort(key=lambda t: (t[0], t[1]))

    temporal_blocks: list[str] = []
    if cap_clean:
        temporal_blocks.append(f"[Caption]\n{cap_clean}")
    for ts, _, kind, txt in timeline:
        tag = f"[Speech {ts:.1f}s]" if kind == "speech" else f"[On-screen {ts:.1f}s]"
        temporal_blocks.append(f"{tag} {txt}")
    temporal_text = "\n".join(temporal_blocks) if temporal_blocks else concat_text

    return {
        "status": "text_bearing",
        "has_text": True,
        "training_text": concat_text,
        "representations": {
            "concat": concat_text,
            "labelled": labelled_text,
            "temporal": temporal_text,
        },
        "included_channels": [kind for kind, _ in parts],
        "content_sha256": sha256_text(normalize_for_match(concat_text) or concat_text),
    }


def assemble_experience_text(
    caption: str,
    speech_text: str,
    ocr_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Backwards-compatible helper returning assembled experience fields."""
    speech_segs = [{"start_s": 0.0, "end_s": 0.0, "text": speech_text}] if speech_text.strip() else []
    return format_training_representations(caption, speech_segs, ocr_items)


def probe_media(path: Path) -> dict[str, Any]:
    """Run ffprobe to inspect video, audio, and embedded subtitle streams."""
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    fmt = info.get("format", {})
    duration_s = float(fmt.get("duration") or 0.0)
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    return {
        "media_sha256": digest(path),
        "size_bytes": path.stat().st_size,
        "duration_s": round(duration_s, 3),
        "has_video": bool(video_streams),
        "has_audio": bool(audio_streams),
        "has_embedded_subtitles": bool(sub_streams),
        "video_codec": video_streams[0].get("codec_name") if video_streams else None,
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
        "width": video_streams[0].get("width") if video_streams else None,
        "height": video_streams[0].get("height") if video_streams else None,
    }


def extract_audio_pcm(path: Path, sample_rate: int = 16000) -> np.ndarray | None:
    """Decode first audio stream to 16 kHz mono float32 PCM; return None if absent/empty."""
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
            "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    audio = np.frombuffer(proc.stdout, dtype="<f4").copy()
    return audio if audio.size > 0 else None


def extract_embedded_subtitles(path: Path) -> list[dict[str, Any]]:
    """Extract first embedded subtitle stream as SRT if present."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-map", "0:s:0", "-f", "srt", "pipe:1"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []
    return parse_srt_or_vtt(proc.stdout.decode("utf-8", errors="replace"))


def sample_ocr_frames(
    path: Path,
    output_dir: Path,
    duration_s: float,
    max_frames: int = 8,
) -> list[dict[str, Any]]:
    """Sample uniformly spaced frames across the full clip for OCR."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = max(0.1, min(1.0, max_frames / max(duration_s, 1.0)))
    completed = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", str(path),
            "-vf", f"fps={fps:.4f},showinfo",
            "-frames:v", str(max_frames),
            "-threads:v", "1",
            str(output_dir / "ocr-%04d.png"),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return []
    timestamps = [
        float(t)
        for t in re.findall(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([\d.e+-]+)", completed.stderr.decode("utf-8", errors="replace"))
    ]
    images = sorted(output_dir.glob("ocr-*.png"))
    results = []
    for idx, image in enumerate(images):
        ts = timestamps[idx] if idx < len(timestamps) else round(idx / fps, 3)
        results.append({"frame_index": idx, "timestamp_s": round(ts, 3), "path": image})
    return results


@dataclass
class WhisperTranscriber:
    model_id: str = WHISPER_MODEL
    revision: str = WHISPER_REVISION
    device: str = "cpu"
    dtype: str = "float32"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        torch_dtype = getattr(torch, self.dtype)
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            revision=self.revision,
            dtype=torch_dtype,
            use_safetensors=True,
            local_files_only=self.local_files_only,
        ).to(self.device)
        self.model.eval()
        self.torch_dtype = torch_dtype

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        chunk_s: float = 28.0,
        stride_s: float = 3.0,
        min_rms: float = 0.0020,
    ) -> dict[str, Any]:
        import torch

        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        if rms < min_rms:
            return {
                "model": {"id": self.model_id, "revision": self.revision},
                "detected_language": None,
                "audio_rms": round(rms, 6),
                "mean_confidence": None,
                "raw_segments": [],
                "segments": [],
                "suppressed_overlap_count": 0,
                "filtered_reason": "below_rms_silence_threshold",
            }
        chunk_samples = int(chunk_s * sample_rate)
        step_samples = max(1, int((chunk_s - stride_s) * sample_rate))
        raw_all: list[dict[str, Any]] = []
        raw_kept: list[dict[str, Any]] = []
        detected_langs: list[str] = []

        offset = 0
        while offset < audio.size:
            window = audio[offset : offset + chunk_samples]
            if window.size < int(0.4 * sample_rate):
                break
            win_rms = float(np.sqrt(np.mean(np.square(window))))
            if win_rms >= min_rms:
                features = self.processor(
                    window, sampling_rate=sample_rate, return_tensors="pt"
                ).input_features.to(self.device, dtype=self.torch_dtype)
                with torch.inference_mode():
                    out = self.model.generate(
                        features,
                        return_dict_in_generate=True,
                        output_scores=True,
                        task="transcribe",
                        max_new_tokens=224,
                        condition_on_prev_tokens=False,
                    )
                seq = out.sequences[0]
                lang = None
                for tok_id in seq[:4].tolist():
                    tok = self.processor.tokenizer.convert_ids_to_tokens(tok_id)
                    if isinstance(tok, str) and tok.startswith("<|") and tok.endswith("|>") and len(tok) in (6, 7):
                        code = tok[2:-2]
                        if code.isalpha():
                            lang = code
                            detected_langs.append(code)
                            break
                probs = []
                gen_len = len(out.scores)
                gen_ids = seq[-gen_len:].tolist() if gen_len else []
                for step_logits, tok_id in zip(out.scores, gen_ids):
                    log_p = torch.log_softmax(step_logits[0].float(), dim=-1)[tok_id].item()
                    if math.isfinite(log_p):
                        probs.append(math.exp(log_p))
                conf = sum(probs) / len(probs) if probs else None
                text = self.processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
                start_s = offset / sample_rate
                end_s = (offset + window.size) / sample_rate
                seg_obj = {
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "text": text,
                    "confidence": round(conf, 4) if conf is not None else None,
                    "language": lang,
                    "rms": round(win_rms, 6),
                }
                raw_all.append(seg_obj)
                norm_l = text.strip().casefold()
                min_conf = 0.65 if win_rms < 0.012 else 0.52
                if (
                    text
                    and norm_l not in _SILENCE_HALLUCINATIONS
                    and not _is_runaway_whisper_loop(text)
                    and (conf is None or conf >= min_conf)
                ):
                    raw_kept.append(seg_obj)
            if offset + chunk_samples >= audio.size:
                break
            offset += step_samples

        segments, suppressed = deduplicate_asr_segments(raw_kept)
        confs = [s["confidence"] for s in segments if s.get("confidence") is not None]
        primary_lang = max(set(detected_langs), key=detected_langs.count) if detected_langs else None
        return {
            "model": {"id": self.model_id, "revision": self.revision},
            "detected_language": primary_lang,
            "audio_rms": round(rms, 6),
            "mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
            "raw_segments": raw_all,
            "segments": segments,
            "suppressed_overlap_count": suppressed,
            "filtered_reason": None if segments else "no_confident_speech_detected",
        }


class RapidOCREngine:
    """Thin wrapper around rapidocr-onnxruntime for offline multilingual OCR."""

    def __init__(self, threads: int | None = None) -> None:
        from rapidocr_onnxruntime import RapidOCR

        options = {"intra_op_num_threads": threads, "inter_op_num_threads": 1} if threads else {}
        self.engine = RapidOCR(**options)

    def run_on_frames(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        observations: list[dict[str, Any]] = []
        for frame in frames:
            result, _ = self.engine(str(frame["path"]))
            if not result:
                continue
            for item in result:
                bbox, text, score = item[0], str(item[1]).strip(), float(item[2])
                if text:
                    observations.append({
                        "frame_index": frame["frame_index"],
                        "timestamp_s": frame["timestamp_s"],
                        "text": text,
                        "confidence": round(score, 4),
                        "bbox": [[round(float(x), 1), round(float(y), 1)] for x, y in bbox],
                    })
        return observations


def extract_audio_file(path: Path, dest_wav: Path, sample_rate: int = 16000) -> bool:
    """Extract 16 kHz mono PCM WAV audio to disk for portable offline/GPU ASR."""
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(path),
            "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dest_wav),
        ],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and dest_wav.is_file() and dest_wav.stat().st_size > 44


def read_wav_float32(path: Path) -> np.ndarray | None:
    """Read a 16-bit mono WAV file into float32 array in [-1, 1] without external audio libs."""
    import wave

    if not path.is_file():
        return None
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    if not frames:
        return None
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return pcm if pcm.size > 0 else None


def stage_video_item(
    video_path: Path,
    *,
    experience_id: str,
    provenance: dict[str, Any],
    audio_dir: Path,
    raw_caption: str | None = None,
    external_subtitles_text: str | None = None,
    ocr_engine: RapidOCREngine | None = None,
    max_ocr_frames: int = 8,
    extract_audio: bool = True,
    extract_subtitles: bool = True,
) -> dict[str, Any]:
    """Run local FFmpeg + subtitle + RapidOCR + audio extraction prior to GPU/CPU ASR."""
    media_info = probe_media(video_path)
    caption = clean_caption_html(raw_caption, filename_stem=video_path.stem)

    subtitles: list[dict[str, Any]] = []
    subtitle_source = "none"
    if extract_subtitles and external_subtitles_text:
        subtitles = parse_srt_or_vtt(external_subtitles_text)
        subtitle_source = "external_subtitles" if subtitles else "none"
    if extract_subtitles and not subtitles and media_info["has_embedded_subtitles"]:
        subtitles = extract_embedded_subtitles(video_path)
        if subtitles:
            subtitle_source = "embedded_stream"

    audio_rel = None
    if extract_audio and media_info["has_audio"]:
        wav_path = audio_dir / f"{experience_id}.wav"
        if extract_audio_file(video_path, wav_path):
            audio_rel = wav_path.name

    raw_ocr: list[dict[str, Any]] = []
    sampled_frame_count = 0
    if media_info["has_video"] and ocr_engine is not None:
        with tempfile.TemporaryDirectory(prefix="reelgpt-ocr-") as tmpdir:
            frames = sample_ocr_frames(video_path, Path(tmpdir), media_info["duration_s"], max_frames=max_ocr_frames)
            sampled_frame_count = len(frames)
            if frames:
                raw_ocr = ocr_engine.run_on_frames(frames)

    return {
        "experience_id": experience_id,
        "provenance": provenance,
        "media": media_info,
        "raw_caption": raw_caption,
        "caption": caption or None,
        "subtitle_source": subtitle_source,
        "subtitles": subtitles,
        "audio_file": audio_rel,
        "sampled_frames": sampled_frame_count,
        "raw_ocr": raw_ocr,
        "ocr_engine": f"rapidocr-onnxruntime=={RAPIDOCR_VERSION}" if ocr_engine else None,
    }


def finalize_staged_item(
    staged: dict[str, Any],
    *,
    audio_dir: Path,
    transcriber: WhisperTranscriber | None,
    min_ocr_confidence: float = 0.55,
) -> dict[str, Any]:
    """Attach ASR (if audio exists), deduplicate faithfully, and preserve raw + assembled representations."""
    media_info = staged["media"]
    caption = staged.get("caption") or ""
    subtitles = staged.get("subtitles") or []

    asr_result: dict[str, Any] = {
        "model": {"id": WHISPER_MODEL, "revision": WHISPER_REVISION} if transcriber else None,
        "detected_language": None,
        "audio_rms": None,
        "mean_confidence": None,
        "raw_segments": [],
        "segments": [],
        "suppressed_overlap_count": 0,
        "filtered_reason": "no_audio_stream",
    }
    if media_info.get("has_audio"):
        asr_result["filtered_reason"] = "audio_decode_failed"
    if staged.get("audio_file"):
        asr_result["filtered_reason"] = "transcriber_disabled"
    if staged.get("audio_file") and transcriber is not None:
        pcm = read_wav_float32(audio_dir / staged["audio_file"])
        if pcm is not None:
            asr_result = transcriber.transcribe(pcm)
        else:
            asr_result["filtered_reason"] = "empty_audio_decode"

    speech_merge = deduplicate_subtitles_and_asr(subtitles, asr_result["segments"])
    ocr_dedup = deduplicate_ocr_observations(
        staged.get("raw_ocr") or [],
        total_frames=int(staged.get("sampled_frames") or 0),
        speech_segments=speech_merge["segments"],
        speech_text=speech_merge["combined_text"],
        min_confidence=min_ocr_confidence,
    )
    assembled = format_training_representations(caption, speech_merge["segments"], ocr_dedup["items"])
    textless_reason = None
    if not assembled["has_text"]:
        textless_reason = (
            "no_caption_speech_or_ocr_text"
            if media_info.get("has_audio")
            else "silent_video_without_caption_or_ocr_text"
        )

    return {
        "experience_id": staged["experience_id"],
        "corpus_kind": "video_ingested",
        "provenance": staged["provenance"],
        "media": media_info,
        "extraction": {
            "caption": caption or None,
            "subtitle_source": staged.get("subtitle_source", "none"),
            "subtitles": subtitles,
            "asr": asr_result,
            "speech_merge": {
                "primary_source": speech_merge["primary_source"],
                "suppressed_asr_count": speech_merge["suppressed_asr_count"],
                "overlap_ratio": speech_merge["overlap_ratio"],
                "segments": speech_merge["segments"],
                "text": speech_merge["combined_text"] or None,
            },
            "ocr": {
                "engine": staged.get("ocr_engine"),
                "sampled_frames": int(staged.get("sampled_frames") or 0),
                "raw_observations": staged.get("raw_ocr") or [],
                **{k: v for k, v in ocr_dedup.items() if k != "combined_text"},
                "text": ocr_dedup["combined_text"] or None,
            },
        },
        "language": (
            (asr_result.get("detected_language") if asr_result["segments"] else None)
            or (staged["provenance"] or {}).get("language")
        ),
        "status": assembled["status"],
        "has_text": assembled["has_text"],
        "textless_reason": textless_reason,
        "included_channels": assembled["included_channels"],
        "training_text": assembled["training_text"],
        "representations": assembled["representations"],
        "content_sha256": assembled["content_sha256"],
        "accidental_duplicate_of": None,
    }


def ingest_video_item(
    video_path: Path,
    *,
    experience_id: str,
    provenance: dict[str, Any],
    raw_caption: str | None = None,
    external_subtitles_text: str | None = None,
    transcriber: WhisperTranscriber | None = None,
    ocr_engine: RapidOCREngine | None = None,
    max_ocr_frames: int = 8,
    min_ocr_confidence: float = 0.55,
) -> dict[str, Any]:
    """Run full offline ingestion on one video file and return a structured experience record."""
    with tempfile.TemporaryDirectory(prefix="reelgpt-ingest-") as tmpdir:
        audio_dir = Path(tmpdir) / "audio"
        staged = stage_video_item(
            video_path,
            experience_id=experience_id,
            provenance=provenance,
            audio_dir=audio_dir,
            raw_caption=raw_caption,
            external_subtitles_text=external_subtitles_text,
            ocr_engine=ocr_engine,
            max_ocr_frames=max_ocr_frames,
        )
        return finalize_staged_item(
            staged,
            audio_dir=audio_dir,
            transcriber=transcriber,
            min_ocr_confidence=min_ocr_confidence,
        )


def flag_accidental_duplicates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag accidental duplicate extractions within a corpus without altering deliberate repeat schedules."""
    seen_media: dict[str, str] = {}
    seen_content: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for rec in records:
        rec = dict(rec)
        media_hash = (rec.get("media") or {}).get("media_sha256")
        content_hash = rec.get("content_sha256")
        dup_of = None
        if media_hash and media_hash in seen_media:
            dup_of = seen_media[media_hash]
        elif content_hash and content_hash in seen_content:
            dup_of = seen_content[content_hash]
        rec["accidental_duplicate_of"] = dup_of
        if media_hash and media_hash not in seen_media:
            seen_media[media_hash] = rec["experience_id"]
        if content_hash and content_hash not in seen_content:
            seen_content[content_hash] = rec["experience_id"]
        out.append(rec)
    return out


def build_corpus_manifest(
    records: list[dict[str, Any]],
    *,
    corpus_name: str,
    corpus_kind: str,
    output_dir: Path,
    notes: str = "",
) -> dict[str, Any]:
    """Write immutable JSONL corpus and manifest with content digests and summary counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    flagged = flag_accidental_duplicates(records)
    corpus_file = output_dir / "corpus.jsonl"
    with corpus_file.open("w", encoding="utf-8") as f:
        for rec in flagged:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    text_bearing = [r for r in flagged if r.get("has_text") and not r.get("accidental_duplicate_of")]
    textless = [r for r in flagged if not r.get("has_text")]
    accidental_dups = [r for r in flagged if r.get("accidental_duplicate_of")]
    lang_counts: dict[str, int] = {}
    channel_counts: dict[str, int] = {}
    license_counts: dict[str, int] = {}
    for r in flagged:
        lang = r.get("language") or "unknown"
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
        lic = (r.get("provenance") or {}).get("license") or "unknown"
        license_counts[lic] = license_counts.get(lic, 0) + 1
        for ch in r.get("included_channels") or []:
            channel_counts[ch] = channel_counts.get(ch, 0) + 1

    manifest = {
        "corpus_name": corpus_name,
        "corpus_kind": corpus_kind,
        "notes": notes,
        "corpus_file": corpus_file.name,
        "corpus_sha256": digest(corpus_file),
        "total_records": len(flagged),
        "unique_text_bearing_count": len(text_bearing),
        "textless_count": len(textless),
        "accidental_duplicate_count": len(accidental_dups),
        "language_counts": dict(sorted(lang_counts.items())),
        "channel_counts": dict(sorted(channel_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "pipeline": {
            "whisper_model": WHISPER_MODEL,
            "whisper_revision": WHISPER_REVISION,
            "ocr_engine": f"rapidocr-onnxruntime=={RAPIDOCR_VERSION}",
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources_manifest", type=Path, help="JSON list of local video descriptors (or staged.json with --from-stage)")
    parser.add_argument("output_dir", type=Path, help="Output directory for corpus.jsonl/manifest.json or staged artifacts")
    parser.add_argument("--corpus-name", default="video-ingested-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--max-ocr-frames", type=int, default=8)
    parser.add_argument("--ocr-threads", type=int, help="Limit CPU inference threads per RapidOCR session")
    parser.add_argument("--stage-only", action="store_true", help="Run FFmpeg + subtitles + RapidOCR + WAV audio extraction without ASR")
    parser.add_argument("--from-stage", action="store_true", help="Run ASR and finalize corpus from a previously staged directory")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, help="Optional cap for pilot runs")
    args = parser.parse_args()
    if args.ocr_threads is not None and args.ocr_threads < 1:
        parser.error("--ocr-threads must be positive")

    if args.stage_only:
        items = json.loads(args.sources_manifest.read_text(encoding="utf-8"))
        if args.limit is not None:
            items = items[: args.limit]
        base_dir = args.sources_manifest.resolve().parent
        args.output_dir.mkdir(parents=True, exist_ok=True)
        audio_dir = args.output_dir / "audio"
        ocr_engine = None if args.skip_ocr else RapidOCREngine(args.ocr_threads)
        staged_items = []
        skipped_errors = []
        for idx, item in enumerate(items, 1):
            video_path = Path(item["local_path"])
            if not video_path.is_absolute():
                video_path = (base_dir / video_path).resolve()
            sub_text = None
            if item.get("subtitle_path"):
                sp = Path(item["subtitle_path"])
                if not sp.is_absolute():
                    sp = (base_dir / sp).resolve()
                if sp.is_file():
                    sub_text = sp.read_text(encoding="utf-8", errors="replace")
            try:
                st = stage_video_item(
                    video_path,
                    experience_id=item["experience_id"],
                    provenance=item["provenance"],
                    audio_dir=audio_dir,
                    raw_caption=item.get("raw_caption"),
                    external_subtitles_text=sub_text,
                    ocr_engine=ocr_engine,
                    max_ocr_frames=args.max_ocr_frames,
                )
            except subprocess.CalledProcessError as err:
                skipped_errors.append({"experience_id": item["experience_id"], "path": str(video_path.name), "error": str(err)})
                print(f"[stage {idx}/{len(items)}] SKIP corrupt media: {item['experience_id']}", flush=True)
                continue
            staged_items.append(st)
            if idx % 15 == 0 or idx == len(items):
                print(f"[stage {idx}/{len(items)}] {st['experience_id']} audio={bool(st['audio_file'])} raw_ocr={len(st['raw_ocr'])}", flush=True)
        write_json(args.output_dir / "staged.json", staged_items)
        if skipped_errors:
            write_json(args.output_dir / "stage-errors.json", skipped_errors)
        print(f"Staged {len(staged_items)} items (skipped_corrupt={len(skipped_errors)}) into {args.output_dir}", flush=True)
        return

    if args.from_stage:
        staged_dir = args.sources_manifest.resolve().parent
        staged_items = json.loads(args.sources_manifest.read_text(encoding="utf-8"))
        if args.limit is not None:
            staged_items = staged_items[: args.limit]
        transcriber = (
            None
            if args.skip_asr
            else WhisperTranscriber(device=args.device, dtype=args.dtype, local_files_only=args.local_files_only)
        )
        records = []
        audio_dir = staged_dir / "audio"
        for idx, st in enumerate(staged_items, 1):
            rec = finalize_staged_item(st, audio_dir=audio_dir, transcriber=transcriber)
            records.append(rec)
            if idx % 15 == 0 or idx == len(staged_items):
                print(f"[asr {idx}/{len(staged_items)}] {rec['experience_id']} -> {rec['status']} channels={rec['included_channels']} lang={rec['language']}", flush=True)
        manifest = build_corpus_manifest(
            records,
            corpus_name=args.corpus_name,
            corpus_kind="video_ingested",
            output_dir=args.output_dir,
            notes="Rights-cleared short-form videos ingested via FFmpeg + multilingual Whisper + RapidOCR (faithful v2).",
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    items = json.loads(args.sources_manifest.read_text(encoding="utf-8"))
    if args.limit is not None:
        items = items[: args.limit]
    base_dir = args.sources_manifest.resolve().parent

    transcriber = (
        None
        if args.skip_asr
        else WhisperTranscriber(device=args.device, dtype=args.dtype, local_files_only=args.local_files_only)
    )
    ocr_engine = None if args.skip_ocr else RapidOCREngine(args.ocr_threads)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        video_path = Path(item["local_path"])
        if not video_path.is_absolute():
            video_path = (base_dir / video_path).resolve()
        sub_text = None
        if item.get("subtitle_path"):
            sp = Path(item["subtitle_path"])
            if not sp.is_absolute():
                sp = (base_dir / sp).resolve()
            if sp.is_file():
                sub_text = sp.read_text(encoding="utf-8", errors="replace")
        rec = ingest_video_item(
            video_path,
            experience_id=item["experience_id"],
            provenance=item["provenance"],
            raw_caption=item.get("raw_caption"),
            external_subtitles_text=sub_text,
            transcriber=transcriber,
            ocr_engine=ocr_engine,
            max_ocr_frames=args.max_ocr_frames,
        )
        records.append(rec)
        if idx % 10 == 0 or idx == len(items):
            print(f"[{idx}/{len(items)}] {rec['experience_id']} -> {rec['status']} channels={rec['included_channels']} lang={rec['language']}", flush=True)

    manifest = build_corpus_manifest(
        records,
        corpus_name=args.corpus_name,
        corpus_kind="video_ingested",
        output_dir=args.output_dir,
        notes="Rights-cleared short-form videos ingested via FFmpeg + multilingual Whisper + RapidOCR (faithful v2).",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
