#!/usr/bin/env python3
"""Local serial video translation & lecture handout pipeline for Apple Silicon.

Pipeline stages (strictly serial to avoid memory contention):
1. Extract 16kHz mono WAV (`audio.wav`)
2. ASR transcription via local Qwen3-ASR server (`transcript.json`)
   - Compatible with both timestamped segments/words and plain-text-only responses
   - Plain-text fallback uses ffmpeg `silencedetect` + bounded window chunking
3. Sliding-window EN->ZH translation via LM Studio (`bilingual.srt`)
4. Styled ASS conversion (`bilingual.ass`, ZH above / EN below)
5. Soft-subtitled MKV muxing (`<stem>.bilingual.mkv`, stream copy)
6. Hard-subtitled MP4 burning (`<stem>.hardsub.mp4`, gracefully skipped if no libass)
7. Structured Markdown lecture handout (`lecture.md`)
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from prompts import (
    build_lecture_messages,
    build_translation_messages,
    format_timestamp_mmss,
)
from subtitle_ass import (
    split_bilingual_items,
    write_bilingual_ass,
    write_bilingual_srt,
)

DEFAULT_OUTPUT_DIR = "/Users/lizhiwen/Documents/Develop/vedio-en2zh/output"
DEFAULT_ASR_URL = os.getenv("ASR_URL", "http://127.0.0.1:1235")
DEFAULT_ASR_MODEL = os.getenv("ASR_MODEL", "qwen3-asr-1.7b")
DEFAULT_ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "en")
DEFAULT_LM_URL = os.getenv("LM_STUDIO_URL", "http://192.168.31.132:1234/v1")
DEFAULT_LM_MODEL = os.getenv("LM_STUDIO_MODEL", "qwen/qwen3.6-35b-a3b")

FFMPEG_CANDIDATES = [
    "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
    "/usr/local/opt/ffmpeg-full/bin/ffmpeg",
]
FFPROBE_CANDIDATES = [
    "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe",
    "/usr/local/opt/ffmpeg-full/bin/ffprobe",
]

SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
SILENCE_END_RE = re.compile(
    r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*silence_duration:\s*([0-9]+(?:\.[0-9]+)?)"
)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


def normalize_lm_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if not clean.endswith("/v1"):
        clean = f"{clean}/v1"
    return clean


def _has_libass(ffmpeg_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    output = proc.stdout + proc.stderr
    return bool(re.search(r"\bass\s+V->V\b", output))


def detect_ffmpeg_tools(explicit_ffmpeg: str | None = None) -> tuple[str, str | None, str]:
    """Return (ffmpeg_for_general_use, ffmpeg_with_libass_or_None, ffprobe_bin)."""
    candidates: list[str] = []
    if explicit_ffmpeg:
        candidates.append(explicit_ffmpeg)
    candidates.extend(FFMPEG_CANDIDATES)
    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        candidates.append(which_ffmpeg)

    existing: list[str] = []
    for path in candidates:
        if path and Path(path).is_file() and os.access(path, os.X_OK):
            if path not in existing:
                existing.append(path)

    if not existing:
        raise RuntimeError("未找到可用的 ffmpeg 可执行文件，请先安装 ffmpeg 或 ffmpeg-full。")

    libass_bin: str | None = None
    for path in existing:
        if _has_libass(path):
            libass_bin = path
            break

    general_bin = libass_bin or existing[0]

    ffprobe_bin: str | None = None
    for path in FFPROBE_CANDIDATES:
        if Path(path).is_file() and os.access(path, os.X_OK):
            ffprobe_bin = path
            break
    if not ffprobe_bin:
        ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("未找到可用的 ffprobe 可执行文件。")

    return general_bin, libass_bin, ffprobe_bin


def run_cmd(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = ""
        if capture:
            detail = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise RuntimeError(
            f"命令执行失败 (exit={proc.returncode}): {' '.join(cmd)}"
            + (f"\n{detail}" if detail else "")
        )
    return proc


def probe_media(ffprobe_bin: str, media_path: Path) -> dict[str, Any]:
    proc = run_cmd(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture=True,
    )
    return json.loads(proc.stdout)


def get_video_geometry_and_duration(info: dict[str, Any]) -> tuple[int, int, float]:
    width, height = 1280, 720
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or width)
            height = int(stream.get("height") or height)
            break
    duration = float(info.get("format", {}).get("duration") or 0.0)
    return width, height, duration


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape file path for ffmpeg `ass='...'` filtergraph syntax."""
    text = str(path.resolve())
    text = text.replace("\\", r"\\")
    text = text.replace(":", r"\:")
    text = text.replace("'", r"\'")
    text = text.replace(",", r"\,")
    text = text.replace("[", r"\[")
    text = text.replace("]", r"\]")
    text = text.replace(";", r"\;")
    return text


def load_glossary(glossary_path: str | None) -> str:
    if not glossary_path:
        return ""
    path = Path(glossary_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"术语表文件不存在: {path}")
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, dict):
            return "\n".join(f"- {k} -> {v}" for k, v in data.items())
        if isinstance(data, list):
            lines = []
            for entry in data:
                if isinstance(entry, dict):
                    src = entry.get("en") or entry.get("term") or entry.get("source")
                    dst = entry.get("zh") or entry.get("translation") or entry.get("target")
                    note = entry.get("note") or ""
                    if src and dst:
                        lines.append(f"- {src} -> {dst}" + (f" ({note})" if note else ""))
                else:
                    lines.append(f"- {entry}")
            return "\n".join(lines)
    return raw


def check_asr_health(asr_url: str) -> dict[str, Any]:
    url = f"{asr_url.rstrip('/')}/health"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_multipart_audio(
    url: str,
    file_path: Path,
    fields: dict[str, str],
    timeout: int = 300,
) -> dict[str, Any]:
    """Upload audio file using stdlib multipart/form-data (zero external deps)."""
    boundary = f"----VideoPipeline{uuid.uuid4().hex}"
    body = bytearray()

    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        )
        body.extend(f"{value}\r\n".encode("utf-8"))

    content_type = mimetypes.guess_type(str(file_path))[0] or "audio/wav"
    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'.encode(
            "utf-8"
        )
    )
    body.extend(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    body.extend(file_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        url,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ASR 请求失败 (HTTP {exc.code}): {err_body}") from exc
    return json.loads(raw)


def detect_speech_windows(
    ffmpeg_bin: str,
    wav_path: Path,
    total_duration: float,
    noise_db: str = "-32dB",
    min_silence: float = 0.45,
    min_seg_sec: float = 1.8,
    max_seg_sec: float = 10.0,
) -> list[tuple[float, float]]:
    """Use ffmpeg silencedetect to split audio into subtitle-friendly windows."""
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-i",
            str(wav_path),
            "-af",
            f"silencedetect=noise={noise_db}:d={min_silence}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    log_text = proc.stderr

    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in log_text.splitlines():
        m_start = SILENCE_START_RE.search(line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = SILENCE_END_RE.search(line)
        if m_end and cur_start is not None:
            silences.append((cur_start, float(m_end.group(1))))
            cur_start = None
    if cur_start is not None and total_duration > cur_start:
        silences.append((cur_start, total_duration))

    # Invert silences into speech intervals (with slight padding kept clean).
    raw_speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in silences:
        if s_start - cursor >= 0.25:
            raw_speech.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if total_duration - cursor >= 0.25:
        raw_speech.append((cursor, total_duration))

    if not raw_speech:
        raw_speech = [(0.0, total_duration)]

    # Merge very short adjacent segments when gap is small.
    merged: list[tuple[float, float]] = []
    for seg_start, seg_end in raw_speech:
        if not merged:
            merged.append((seg_start, seg_end))
            continue
        prev_start, prev_end = merged[-1]
        if (prev_end - prev_start < min_seg_sec) and (seg_end - prev_start <= max_seg_sec):
            merged[-1] = (prev_start, seg_end)
        else:
            merged.append((seg_start, seg_end))

    # Split overly long segments evenly into bounded windows <= max_seg_sec.
    bounded: list[tuple[float, float]] = []
    for seg_start, seg_end in merged:
        dur = seg_end - seg_start
        if dur <= max_seg_sec:
            bounded.append((round(seg_start, 3), round(seg_end, 3)))
        else:
            chunks = int(dur // max_seg_sec) + (1 if dur % max_seg_sec > 0.01 else 0)
            step = dur / chunks
            for idx in range(chunks):
                cs = seg_start + idx * step
                ce = seg_end if idx == chunks - 1 else seg_start + (idx + 1) * step
                bounded.append((round(cs, 3), round(ce, 3)))

    return bounded


def extract_audio_wav(
    ffmpeg_bin: str,
    video_path: Path,
    wav_path: Path,
    clip_seconds: float | None = None,
) -> None:
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path)]
    if clip_seconds is not None and clip_seconds > 0:
        cmd.extend(["-t", f"{clip_seconds:.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)])
    run_cmd(cmd, capture=True)


def extract_wav_slice(
    ffmpeg_bin: str,
    src_wav: Path,
    dst_wav: Path,
    start: float,
    end: float,
) -> None:
    duration = max(0.2, end - start)
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(src_wav),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        capture=True,
    )


def transcribe_audio_to_json(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    wav_path: Path,
    transcript_path: Path,
    asr_url: str,
    asr_model: str,
    asr_language: str,
    max_seg_sec: float = 10.0,
) -> dict[str, Any]:
    health = check_asr_health(asr_url)
    log(
        "ASR",
        f"服务健康: model={health.get('asr_model')}, loaded={health.get('asr_loaded')}, "
        f"backend={health.get('asr_backend')}",
    )

    wav_info = probe_media(ffprobe_bin, wav_path)
    total_duration = float(wav_info.get("format", {}).get("duration") or 0.0)
    endpoint = f"{asr_url.rstrip('/')}/v1/audio/transcriptions"

    windows = detect_speech_windows(
        ffmpeg_bin,
        wav_path,
        total_duration,
        max_seg_sec=max_seg_sec,
    )
    log("ASR", f"音轨时长 {total_duration:.2f}s，切分为 {len(windows)} 个语音窗口")

    segments_out: list[dict[str, Any]] = []
    next_id = 1
    with tempfile.TemporaryDirectory(prefix="asr-chunks-") as tmpdir:
        tmp = Path(tmpdir)
        for idx, (win_start, win_end) in enumerate(windows, start=1):
            chunk_wav = tmp / f"chunk_{idx:04d}.wav"
            extract_wav_slice(ffmpeg_bin, wav_path, chunk_wav, win_start, win_end)
            t0 = time.perf_counter()
            resp = post_multipart_audio(
                endpoint,
                chunk_wav,
                fields={
                    "model": asr_model,
                    "language": asr_language,
                    "response_format": "verbose_json",
                },
                timeout=300,
            )
            elapsed = time.perf_counter() - t0

            # Compatibility layer: handle timestamped segments/words if server provides them.
            if isinstance(resp.get("segments"), list) and resp["segments"]:
                for seg in resp["segments"]:
                    text = str(seg.get("text") or "").strip()
                    if not text:
                        continue
                    s = win_start + float(seg.get("start", 0.0))
                    e = win_start + float(seg.get("end", max(0.2, win_end - win_start)))
                    segments_out.append(
                        {"id": next_id, "start": round(s, 3), "end": round(e, 3), "en": text}
                    )
                    next_id += 1
            elif isinstance(resp.get("words"), list) and resp["words"]:
                words = resp["words"]
                text = " ".join(str(w.get("word") or w.get("text") or "").strip() for w in words).strip()
                if text:
                    s = win_start + float(words[0].get("start", 0.0))
                    e = win_start + float(words[-1].get("end", max(0.2, win_end - win_start)))
                    segments_out.append(
                        {"id": next_id, "start": round(s, 3), "end": round(e, 3), "en": text}
                    )
                    next_id += 1
            else:
                text = str(resp.get("text") or "").strip()
                if text:
                    segments_out.append(
                        {
                            "id": next_id,
                            "start": round(win_start, 3),
                            "end": round(win_end, 3),
                            "en": text,
                        }
                    )
                    next_id += 1
            log(
                "ASR",
                f"  窗口 {idx}/{len(windows)} [{format_timestamp_mmss(win_start)}-{format_timestamp_mmss(win_end)}] "
                f"({elapsed:.2f}s) -> {str(resp.get('text') or '').strip()[:80]}",
            )

    payload = {
        "duration": round(total_duration, 3),
        "language": asr_language,
        "model": asr_model,
        "segments": segments_out,
    }
    transcript_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def strip_thinking(text: str) -> str:
    return THINK_BLOCK_RE.sub("", text).strip()


def call_lm_studio(
    lm_base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 8192,
    timeout: int = 300,
) -> str:
    url = f"{normalize_lm_base_url(lm_base_url)}/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    return strip_thinking(str(content))


def extract_json_array(raw: str) -> list[dict[str, Any]]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, list):
            return parsed
    raise ValueError(f"无法从 LM Studio 输出解析 JSON 数组: {cleaned[:300]}")


def translate_segments_to_srt(
    segments: list[dict[str, Any]],
    srt_path: Path,
    translated_json_path: Path,
    lm_base_url: str,
    lm_model: str,
    glossary_text: str,
    batch_size: int = 10,
) -> list[dict[str, Any]]:
    translated_map: dict[int, str] = {}
    total = len(segments)
    for start_idx in range(0, total, batch_size):
        batch = segments[start_idx : start_idx + batch_size]
        prev_ctx = segments[max(0, start_idx - 3) : start_idx]
        next_ctx = segments[start_idx + batch_size : min(total, start_idx + batch_size + 2)]
        messages = build_translation_messages(batch, prev_ctx, next_ctx, glossary_text)

        parsed: list[dict[str, Any]] | None = None
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                t0 = time.perf_counter()
                raw = call_lm_studio(lm_base_url, lm_model, messages, temperature=0.2, max_tokens=8192)
                parsed = extract_json_array(raw)
                log(
                    "LLM",
                    f"  翻译批次 {start_idx + 1}-{start_idx + len(batch)}/{total} "
                    f"(第{attempt}次, {time.perf_counter() - t0:.2f}s) 成功",
                )
                break
            except (urllib.error.URLError, ValueError, json.JSONDecodeError) as exc:
                last_err = exc
                log(
                    "LLM",
                    f"  翻译批次 {start_idx + 1}-{start_idx + len(batch)} 第{attempt}次失败: {exc}",
                )
                time.sleep(1.5)

        if parsed is None:
            log("LLM", f"  批次解析连续失败，保留英文原文降级处理: {last_err}")
            for item in batch:
                translated_map[int(item["id"])] = str(item["en"]).strip()
        else:
            by_id: dict[int, str] = {}
            for entry in parsed:
                if isinstance(entry, dict) and "id" in entry and "zh" in entry:
                    try:
                        by_id[int(entry["id"])] = str(entry["zh"]).strip()
                    except (TypeError, ValueError):
                        continue
            for item in batch:
                item_id = int(item["id"])
                translated_map[item_id] = by_id.get(item_id) or str(item["en"]).strip()

    bilingual_items: list[dict[str, Any]] = []
    srt_blocks: list[str] = []
    for idx, item in enumerate(segments, start=1):
        item_id = int(item["id"])
        en = str(item["en"]).strip()
        zh = translated_map.get(item_id, en).strip()
        bilingual_items.append(
            {
                "id": item_id,
                "start": float(item["start"]),
                "end": float(item["end"]),
                "zh": zh,
                "en": en,
            }
        )
        srt_blocks.append(
            f"{idx}\n"
            f"{format_srt_time(float(item['start']))} --> {format_srt_time(float(item['end']))}\n"
            f"{zh}\n{en}\n"
        )

    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")
    translated_json_path.write_text(
        json.dumps(bilingual_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bilingual_items


def align_words_with_mlx_whisper(
    wav_path: Path,
    segments: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Optional word-level timestamp alignment via local `mlx_whisper`.

    Only attaches `words` timing arrays; never overwrites ASR transcript text.
    Returns (segments, aligned_ok).
    """
    try:
        import mlx_whisper  # type: ignore
    except Exception:
        return segments, False

    try:
        log("ALIGN", "正在使用 mlx_whisper 执行词级时间戳对齐（仅取词轴，保留原转写文本）...")
        result = mlx_whisper.transcribe(
            str(wav_path),
            language="en",
            word_timestamps=True,
            verbose=False,
        )
        all_words: list[dict[str, Any]] = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                all_words.append(
                    {
                        "word": str(w.get("word") or "").strip(),
                        "start": float(w.get("start", 0.0)),
                        "end": float(w.get("end", 0.0)),
                    }
                )
        if not all_words:
            return segments, False

        for item in segments:
            s = float(item["start"])
            e = float(item["end"])
            matched = [w for w in all_words if s - 0.15 <= w["start"] <= e + 0.15]
            if matched:
                item["words"] = matched
        log("ALIGN", f"词级对齐完成，共匹配 {len(all_words)} 个词时间戳")
        return segments, True
    except Exception as exc:
        log("ALIGN", f"mlx_whisper 词级对齐失败，将自动降级为 phrase 模式: {exc}")
        return segments, False


def mux_softsub_mkv(
    ffmpeg_bin: str,
    video_path: Path,
    srt_path: Path,
    mkv_path: Path,
    clip_seconds: float | None = None,
) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(srt_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-map",
        "1:0",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=mul",
        "-metadata:s:s:0",
        "title=Bilingual ZH/EN",
        "-disposition:s:0",
        "default",
    ]
    # Place -t as an OUTPUT option so MKV stream-copy honors clip duration strictly.
    if clip_seconds is not None and clip_seconds > 0:
        cmd.extend(["-t", f"{clip_seconds:.3f}"])
    cmd.append(str(mkv_path))
    run_cmd(cmd, capture=True)


def burn_hardsub_mp4(
    libass_ffmpeg_bin: str,
    video_path: Path,
    ass_path: Path,
    mp4_path: Path,
    clip_seconds: float | None = None,
) -> None:
    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    cmd = [
        libass_ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"ass='{escaped_ass}'",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
    ]
    if clip_seconds is not None and clip_seconds > 0:
        cmd.extend(["-t", f"{clip_seconds:.3f}"])
    cmd.append(str(mp4_path))
    run_cmd(cmd, capture=True)


def generate_lecture_md(
    video_title: str,
    duration_seconds: float,
    bilingual_items: list[dict[str, Any]],
    lecture_path: Path,
    lm_base_url: str,
    lm_model: str,
    glossary_text: str,
) -> None:
    messages = build_lecture_messages(video_title, duration_seconds, bilingual_items, glossary_text)
    t0 = time.perf_counter()
    md = call_lm_studio(lm_base_url, lm_model, messages, temperature=0.3, max_tokens=8192)
    log("LECTURE", f"讲义生成完成 ({time.perf_counter() - t0:.2f}s)")
    lecture_path.write_text(md.strip() + "\n", encoding="utf-8")


def print_ffprobe_summary(ffprobe_bin: str, media_path: Path) -> None:
    info = probe_media(ffprobe_bin, media_path)
    fmt = info.get("format", {})
    size_mb = int(fmt.get("size") or 0) / (1024 * 1024)
    duration = float(fmt.get("duration") or 0.0)
    print(f"  - 文件: {media_path.name} ({size_mb:.2f} MB, {duration:.2f}s)")
    for s in info.get("streams", []):
        ctype = s.get("codec_type")
        cname = s.get("codec_name")
        if ctype == "video":
            print(f"    * [video] {cname} {s.get('width')}x{s.get('height')}")
        elif ctype == "audio":
            print(f"    * [audio] {cname} {s.get('sample_rate')}Hz ch={s.get('channels')}")
        elif ctype == "subtitle":
            tags = s.get("tags") or {}
            print(
                f"    * [subtitle] {cname} lang={tags.get('language', '')} "
                f"title={tags.get('title', '')}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local EN->ZH video subtitle & lecture handout pipeline."
    )
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for pipeline artifacts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--glossary",
        default=None,
        help="Optional glossary file (.json or .txt)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing non-empty intermediate artifacts",
    )
    parser.add_argument(
        "--clip-seconds",
        type=float,
        default=None,
        help="Process only the first N seconds (for smoke testing)",
    )
    parser.add_argument("--asr-url", default=DEFAULT_ASR_URL, help="Local ASR server URL")
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL, help="ASR model id")
    parser.add_argument("--asr-language", default=DEFAULT_ASR_LANGUAGE, help="ASR source language")
    parser.add_argument("--lm-url", default=DEFAULT_LM_URL, help="LM Studio OpenAI-compatible URL")
    parser.add_argument("--lm-model", default=DEFAULT_LM_MODEL, help="LM Studio model id")
    parser.add_argument("--font", default="PingFang SC", help="Subtitle font family for ASS")
    parser.add_argument(
        "--karaoke-mode",
        choices=["phrase", "word", "none"],
        default="phrase",
        help="Subtitle karaoke mode (default: phrase)",
    )
    parser.add_argument(
        "--box-style",
        choices=["box", "outline"],
        default="box",
        help="ASS backdrop style: translucent dark box (default) or thin outline",
    )
    parser.add_argument("--ffmpeg-bin", default=None, help="Explicit ffmpeg binary path")
    parser.add_argument("--batch-size", type=int, default=10, help="Subtitles per LLM translation batch")
    parser.add_argument("--max-seg-sec", type=float, default=10.0, help="Max ASR chunk duration (seconds)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    video_path = Path(args.input).expanduser().resolve()
    if not video_path.is_file():
        print(f"错误: 输入视频不存在: {video_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    general_ffmpeg, libass_ffmpeg, ffprobe_bin = detect_ffmpeg_tools(args.ffmpeg_bin)
    log("INIT", f"ffmpeg (通用): {general_ffmpeg}")
    if libass_ffmpeg:
        log("INIT", f"ffmpeg (libass 硬字幕): {libass_ffmpeg}")
    else:
        log(
            "INIT",
            "未探测到带 libass 的 ffmpeg，将优雅降级（跳过硬字幕 MP4 烧录）。"
            "如需生成硬字幕 MP4，请执行: brew install ffmpeg-full",
        )
    log("INIT", f"ASR: {args.asr_url} (model={args.asr_model}, lang={args.asr_language})")
    log("INIT", f"LM Studio: {normalize_lm_base_url(args.lm_url)} (model={args.lm_model})")
    log("INIT", f"输出目录: {output_dir}")

    glossary_text = load_glossary(args.glossary)
    if glossary_text:
        log("INIT", f"已加载术语表: {args.glossary}")

    video_info = probe_media(ffprobe_bin, video_path)
    width, height, full_duration = get_video_geometry_and_duration(video_info)
    effective_duration = (
        min(full_duration, args.clip_seconds)
        if args.clip_seconds is not None and args.clip_seconds > 0
        else full_duration
    )
    stem = video_path.stem
    if args.clip_seconds is not None and args.clip_seconds > 0:
        log("INIT", f"冒烟模式: 仅处理前 {effective_duration:.1f}s (原视频 {full_duration:.1f}s)")

    audio_wav = output_dir / "audio.wav"
    transcript_json = output_dir / "transcript.json"
    bilingual_srt = output_dir / "bilingual.srt"
    bilingual_json = output_dir / "bilingual.json"
    bilingual_ass = output_dir / "bilingual.ass"
    mkv_path = output_dir / f"{stem}.bilingual.mkv"
    mp4_path = output_dir / f"{stem}.hardsub.mp4"
    lecture_md = output_dir / "lecture.md"

    # Stage 1: Extract audio
    if args.resume and audio_wav.is_file() and audio_wav.stat().st_size > 0:
        log("AUDIO", f"复用已有 {audio_wav.name}")
    else:
        log("AUDIO", "正在抽取 16kHz 单声道音轨...")
        extract_audio_wav(general_ffmpeg, video_path, audio_wav, args.clip_seconds)
        log("AUDIO", f"已落盘: {audio_wav}")

    # Stage 2: ASR transcription
    if args.resume and transcript_json.is_file() and transcript_json.stat().st_size > 0:
        log("ASR", f"复用已有 {transcript_json.name}")
        transcript_data = json.loads(transcript_json.read_text(encoding="utf-8"))
    else:
        transcript_data = transcribe_audio_to_json(
            general_ffmpeg,
            ffprobe_bin,
            audio_wav,
            transcript_json,
            args.asr_url,
            args.asr_model,
            args.asr_language,
            max_seg_sec=args.max_seg_sec,
        )
        log("ASR", f"已落盘: {transcript_json} ({len(transcript_data['segments'])} 条)")

    segments = transcript_data.get("segments", [])
    if not segments:
        print("错误: ASR 未转写出任何文本片段。", file=sys.stderr)
        return 1

    # Stage 3: Translation -> bilingual.json + compact bilingual.srt
    if (
        args.resume
        and bilingual_srt.is_file()
        and bilingual_srt.stat().st_size > 0
        and bilingual_json.is_file()
        and bilingual_json.stat().st_size > 0
    ):
        log("LLM", f"复用已有 {bilingual_srt.name}")
        bilingual_items = json.loads(bilingual_json.read_text(encoding="utf-8"))
    else:
        log("LLM", f"正在滑窗翻译 {len(segments)} 条字幕...")
        bilingual_items = translate_segments_to_srt(
            segments,
            bilingual_srt,
            bilingual_json,
            args.lm_url,
            args.lm_model,
            glossary_text,
            batch_size=args.batch_size,
        )
        log("LLM", f"已落盘: {bilingual_srt}")

    # Optional word-level alignment for karaoke `word` mode.
    effective_karaoke_mode = args.karaoke_mode
    if effective_karaoke_mode == "word":
        has_words = any(isinstance(item.get("words"), list) and item["words"] for item in bilingual_items)
        if not has_words:
            bilingual_items, aligned_ok = align_words_with_mlx_whisper(audio_wav, bilingual_items)
            if aligned_ok:
                bilingual_json.write_text(
                    json.dumps(bilingual_items, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            else:
                log("ALIGN", "当前环境未提供词级时间戳（mlx_whisper 不可用），自动降级为 phrase 模式。")
                effective_karaoke_mode = "phrase"

    # Compact 1-line ZH + 1-line EN splitting (shared by SRT and ASS).
    compact_items = split_bilingual_items(bilingual_items)
    write_bilingual_srt(compact_items, bilingual_srt)
    log("SUB", f"紧凑短句切分: {len(bilingual_items)} 条 -> {len(compact_items)} 条短句，已更新 {bilingual_srt.name}")

    # Stage 4: Compact cinematic ASS (ZH top white, EN bottom karaoke)
    write_bilingual_ass(
        compact_items,
        bilingual_ass,
        width=width,
        height=height,
        font_name=args.font,
        karaoke_mode=effective_karaoke_mode,
        box_style=args.box_style,
    )
    log(
        "ASS",
        f"已落盘: {bilingual_ass} ({width}x{height}, font={args.font}, "
        f"karaoke={effective_karaoke_mode}, style={args.box_style})",
    )

    # Stage 5: Soft-subtitled MKV
    if args.resume and mkv_path.is_file() and mkv_path.stat().st_size > 0:
        log("MKV", f"复用已有 {mkv_path.name}")
    else:
        log("MKV", "正在封装双语软字幕 MKV (流拷贝)...")
        mux_softsub_mkv(general_ffmpeg, video_path, bilingual_srt, mkv_path, args.clip_seconds)
        log("MKV", f"已落盘: {mkv_path}")

    # Stage 6: Hard-subtitled MP4 (graceful degradation if no libass)
    hardsub_generated = False
    if libass_ffmpeg is None:
        log(
            "MP4",
            "跳过硬字幕烧录：当前未检测到支持 libass (ass 滤镜) 的 ffmpeg。"
            "请运行 `brew install ffmpeg-full` 后使用 `--resume` 补跑硬字幕 MP4。",
        )
    elif args.resume and mp4_path.is_file() and mp4_path.stat().st_size > 0:
        log("MP4", f"复用已有 {mp4_path.name}")
        hardsub_generated = True
    else:
        log("MP4", "正在烧录双语硬字幕 MP4...")
        burn_hardsub_mp4(libass_ffmpeg, video_path, bilingual_ass, mp4_path, args.clip_seconds)
        log("MP4", f"已落盘: {mp4_path}")
        hardsub_generated = True

    # Stage 7: Lecture Markdown
    if args.resume and lecture_md.is_file() and lecture_md.stat().st_size > 0:
        log("LECTURE", f"复用已有 {lecture_md.name}")
    else:
        log("LECTURE", "正在生成 Markdown 教学讲义...")
        generate_lecture_md(
            stem,
            effective_duration,
            bilingual_items,
            lecture_md,
            args.lm_url,
            args.lm_model,
            glossary_text,
        )
        log("LECTURE", f"已落盘: {lecture_md}")

    # Summary & ffprobe duration consistency check
    print("\n=== ffprobe 校验摘要 ===")
    durations_check: list[tuple[str, float]] = []
    for media in (audio_wav, mkv_path, mp4_path if hardsub_generated else None):
        if media is not None and media.is_file():
            info = probe_media(ffprobe_bin, media)
            dur = float(info.get("format", {}).get("duration") or 0.0)
            durations_check.append((media.name, dur))
            if media.suffix.lower() in {".mkv", ".mp4"}:
                print_ffprobe_summary(ffprobe_bin, media)

    if libass_ffmpeg is None:
        print("  - [提示] 硬字幕 MP4 已优雅跳过（缺少 libass）。安装 `brew install ffmpeg-full` 后加 `--resume` 即可补齐。")

    if durations_check:
        last_sub_end = max((float(x["end"]) for x in compact_items), default=0.0)
        durations_check.append((bilingual_srt.name + " (末条字幕)", last_sub_end))
        print("\n=== output/ 产物时长一致性校验 ===")
        max_ref = max(d for _, d in durations_check)
        min_ref = min(d for _, d in durations_check)
        for name, d in durations_check:
            flag = "OK" if abs(d - effective_duration) <= 1.5 else "WARN"
            print(f"  - [{flag}] {name}: {d:.2f}s (目标 {effective_duration:.2f}s)")
        spread = max_ref - min_ref
        print(f"  - 最大时长差: {spread:.2f}s")

    mid_ts = format_timestamp_mmss(effective_duration * 0.5)
    end_ts = format_timestamp_mmss(max(0.0, effective_duration - 5.0))
    print("\n=== 建议人工抽检时间轴 ===")
    print(f"  1. 开头: 00:00 - 00:15")
    print(f"  2. 术语/公式密集段（参考中段）: {mid_ts}")
    print(f"  3. 结尾: {end_ts} - {format_timestamp_mmss(effective_duration)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
