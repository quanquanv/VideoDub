#!/usr/bin/env python3
"""Reuse existing transcript.json + IndexTTS-2.5 multilingual dubbing pipeline (EN -> JA).

Design constraints:
- Strictly NO ASR re-run; consumes existing `output/transcript.json`.
- Strictly serial execution (LM Studio -> release/finish -> memory check -> TTS -> mux).
- Voice cloning registry (`~/video_pipeline/voices/registry.json`) for easy voice swapping.
- Task status hook (`--status-file`) ready for future Web UI integration.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import urllib.request
from pipeline import (
    DEFAULT_LM_MODEL,
    DEFAULT_LM_URL,
    DEFAULT_OUTPUT_DIR,
    detect_ffmpeg_tools,
    escape_ffmpeg_filter_path,
    extract_json_array,
    get_video_geometry_and_duration,
    log,
    normalize_lm_base_url,
    print_ffprobe_summary,
    probe_media,
    run_cmd,
    strip_thinking,
)


def call_lm_studio_no_think(
    lm_base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 8192,
    timeout: int = 300,
) -> str:
    """Call LM Studio with reasoning_effort=none so Qwen3.6 outputs clean JSON without thinking."""
    url = f"{normalize_lm_base_url(lm_base_url)}/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "reasoning_effort": "none",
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
from prompts import format_timestamp_mmss
from subtitle_ass import split_bilingual_items, write_bilingual_ass, write_bilingual_srt
from tts_client import (
    DEFAULT_INDEXTTS_DIR,
    DEFAULT_INDEXTTS_MODEL,
    DEFAULT_TTS_BACKEND,
    DEFAULT_TTS_URL,
    TTSConfig,
    UnifiedTTSClient,
    get_macos_memory_headroom_gb,
)

DEFAULT_VIDEO = "/Users/lizhiwen/Documents/Develop/vedio-en2zh/Hotel Brain_US Market Concept Overview.mp4"
DEFAULT_TRANSCRIPT = f"{DEFAULT_OUTPUT_DIR}/transcript.json"
DEFAULT_AUDIO_WAV = f"{DEFAULT_OUTPUT_DIR}/audio.wav"
DEFAULT_VOICE_REGISTRY = str(SCRIPT_DIR / "voices" / "registry.json")
SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
SILENCE_END_RE = re.compile(
    r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*silence_duration:\s*([0-9]+(?:\.[0-9]+)?)"
)


class StatusReporter:
    """Lightweight JSON task status hook for future Web UI reuse."""

    def __init__(
        self,
        status_file: Path | None = None,
        callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.status_file = status_file
        self.callback = callback
        self.started_at = time.time()

    def emit(
        self,
        stage: str,
        progress: float,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "stage": stage,
            "progress": round(max(0.0, min(1.0, progress)), 3),
            "message": message,
            "elapsed_sec": round(time.time() - self.started_at, 2),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if extra:
            payload.update(extra)
        if self.status_file:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            self.status_file.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if self.callback:
            self.callback(payload)


def resolve_voice_ref(
    voice_ref_arg: str,
    voice_id_arg: str,
    registry_path: Path,
    default_ref_wav: Path,
) -> tuple[str, Path, float]:
    """Return (resolved_voice_id, ref_wav_path, default_speed)."""
    if voice_ref_arg:
        return voice_id_arg or "custom", Path(voice_ref_arg).expanduser(), 1.0

    if registry_path.is_file():
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        vid = voice_id_arg or str(data.get("default_voice_id") or "")
        voices = data.get("voices") or {}
        if vid and vid in voices:
            entry = voices[vid]
            ref_path = Path(str(entry["ref_wav"])).expanduser()
            speed = float(entry.get("default_speed", 1.0))
            return vid, ref_path, speed
        if voice_id_arg:
            raise KeyError(f"voice_id '{voice_id_arg}' 未在 {registry_path} 中找到")

    return "temp_source", default_ref_wav, 1.0


def find_clean_ref_window(
    audio_wav: Path,
    ffmpeg_bin: str,
    target_dur: float = 8.0,
    scan_limit_sec: float = 60.0,
) -> tuple[float, float, str]:
    """Find a clean ~8s speech window via silencedetect; fallback to 00:00:01-00:00:09."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(audio_wav),
        "-t",
        str(scan_limit_sec),
        "-af",
        "silencedetect=noise=-32dB:d=0.25",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stderr = proc.stderr

    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in stderr.splitlines():
        ms = SILENCE_START_RE.search(line)
        if ms:
            cur_start = float(ms.group(1))
            continue
        me = SILENCE_END_RE.search(line)
        if me:
            end_t = float(me.group(1))
            dur = float(me.group(2))
            start_t = cur_start if cur_start is not None else max(0.0, end_t - dur)
            silences.append((start_t, end_t))
            cur_start = None

    # Build contiguous speech intervals (ignoring very short breath pauses < 0.45s).
    speech_spans: list[tuple[float, float]] = []
    prev_end = 0.0
    for s_start, s_end in silences:
        if s_start - prev_end >= 0.4:
            if speech_spans and (prev_end - speech_spans[-1][1]) < 0.45:
                speech_spans[-1] = (speech_spans[-1][0], s_start)
            else:
                speech_spans.append((prev_end, s_start))
        prev_end = s_end
    if scan_limit_sec - prev_end >= 0.4:
        speech_spans.append((prev_end, scan_limit_sec))

    # Prefer a span starting >= 1.5s that can hold target_dur cleanly.
    for s_start, s_end in speech_spans:
        adj_start = max(s_start + 0.1, 1.5) if s_start < 1.5 else s_start + 0.1
        if s_end - adj_start >= target_dur:
            return round(adj_start, 3), round(adj_start + target_dur, 3), "silencedetect"

    return 1.0, 1.0 + target_dur, "fallback_1_to_9"


def extract_ref_voice_wav(
    audio_wav: Path,
    out_ref_wav: Path,
    ffmpeg_bin: str,
    target_dur: float = 8.0,
    resume: bool = False,
) -> dict[str, Any]:
    if resume and out_ref_wav.is_file() and out_ref_wav.stat().st_size > 1000:
        log("ref_voice", f"复用已有参考音色: {out_ref_wav}")
        return {"path": str(out_ref_wav), "reused": True}

    start_t, end_t, method = find_clean_ref_window(audio_wav, ffmpeg_bin, target_dur=target_dur)
    out_ref_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_t:.3f}",
        "-to",
        f"{end_t:.3f}",
        "-i",
        str(audio_wav),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-af",
        "highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11",
        "-c:a",
        "pcm_s16le",
        str(out_ref_wav),
    ]
    run_cmd(cmd)
    log(
        "ref_voice",
        f"已裁剪临时参考音色: {out_ref_wav} ({start_t:.2f}s–{end_t:.2f}s, method={method})",
    )
    return {"path": str(out_ref_wav), "start": start_t, "end": end_t, "method": method}


def build_ja_dub_messages(
    batch: list[dict[str, Any]],
    prev_context: list[dict[str, Any]],
    next_context: list[dict[str, Any]],
) -> list[dict[str, str]]:
    system_prompt = (
        "あなたはホテル業界・SaaS解説動画の専門日本語ローカライズ翻訳者兼ナレーション台本ライターです。\n"
        "英語の字幕セグメントを、自然で聞き取りやすい話し言葉の日本語ナレーション台本に翻訳してください。\n"
        "厳守事項：\n"
        "1. 出力は有効な JSON 配列のみ（Markdown コードブロックや説明文は一切付けない）。\n"
        "2. 各要素は必ず次のフィールドを持つオブジェクトにする：\n"
        '   - "id": 整数（入力と厳密に一致）\n'
        '   - "ja": 自然な口語日本語（画面字幕にも使う）\n'
        '   - "ja_reading": TTS 読み上げ用ヒント（読み間違えやすい漢字や略語がある場合のみ、ひらがな/カタカナで補助したテキスト。問題なければ ja と同じでよい）\n'
        '   - "notes": 補足メモ（省略可、空文字でよい）\n'
        "3. PMS、OTA、BAR、HVAC、ADR、RevPAR などの業界略語・固有名詞（例：Linden Hotel、Austin）はそのまま残す。\n"
        "4. 各セグメントには target_dur（秒）が与えられている。日本語で自然な話す速さ（目安 5.5〜7.0 文字/秒）に収まるよう、意味を落とさず簡潔に整える。\n"
        "5. 入力順を厳守し、結合・分割・欠落を絶対にしないこと。絵文字は使用しない。"
    )

    prev_lines = "\n".join(
        f"[{format_timestamp_mmss(float(x['start']))}] {x['en']}" for x in prev_context
    ) or "(なし)"
    next_lines = "\n".join(
        f"[{format_timestamp_mmss(float(x['start']))}] {x['en']}" for x in next_context
    ) or "(なし)"

    payload = []
    for item in batch:
        dur = max(0.8, round(float(item["end"]) - float(item["start"]), 2))
        max_chars = max(8, int(round(dur * 6.8)))
        payload.append(
            {
                "id": int(item["id"]),
                "target_dur": dur,
                "max_chars": max_chars,
                "en": str(item["en"]).strip(),
            }
        )

    user_prompt = (
        f"【直前の文脈（参考のみ、出力しない）】\n{prev_lines}\n\n"
        f"【直後の文脈（参考のみ、出力しない）】\n{next_lines}\n\n"
        "【翻訳対象セグメント（同じ長さの JSON 配列で返す）】\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        '出力例：[{"id": 1, "ja": "...", "ja_reading": "...", "notes": ""}]'
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_ja_lecture_messages(
    video_title: str,
    duration_seconds: float,
    dub_items: list[dict[str, Any]],
) -> list[dict[str, str]]:
    system_prompt = (
        "あなたはビジネス・ホテルテック解説動画の講義ノート作成の専門家です。\n"
        "タイムスタンプ付きの英日対訳スクリプトから、検索・復習しやすい日本語 Markdown 講義資料を作成してください。\n"
        "厳守事項：\n"
        "1. 簡潔・正確・プロフェッショナルな日本語で書く（絵文字なし）。\n"
        "2. PMS、OTA、BAR、HVAC などの専門用語と英語原語を保持する。\n"
        "3. 各章・重要ポイントには `[MM:SS]` のタイムスタンプを付ける。\n"
        "4. スクリプトにない事実や数値は絶対に創作しない。"
    )
    lines = []
    for item in dub_items:
        ts = format_timestamp_mmss(float(item["start"]))
        lines.append(f"[{ts}] JA: {item['ja']} | EN: {item['en']}")
    user_prompt = (
        f"動画タイトル：{video_title}\n"
        f"動画時間：{format_timestamp_mmss(duration_seconds)}\n\n"
        "以下の構成で Markdown 講義ノートを出力してください：\n"
        f"# {video_title} — 日本語解説ノート\n\n"
        "## 概要\n2〜4文で核心テーマと結論をまとめる。\n\n"
        "## タイムライン別セクション\n論理的な段落ごとに小見出し（`[MM:SS]` 付き）と箇条書き要点。\n\n"
        "## 核心コンセプト\n重要な仕組み・論点・運用ポイント（`[MM:SS]` 出典付き）。\n\n"
        "## 用語集\nMarkdown 表：| 英語用語 | 日本語表記 | 簡潔な説明 | 初出 |\n\n"
        "以下がスクリプトです：\n"
        + "\n".join(lines)
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def translate_segments_to_ja(
    segments: list[dict[str, Any]],
    lm_base_url: str,
    lm_model: str,
    batch_size: int = 10,
    context_window: int = 2,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    total = len(segments)
    for start_idx in range(0, total, batch_size):
        batch = segments[start_idx : start_idx + batch_size]
        prev_ctx = segments[max(0, start_idx - context_window) : start_idx]
        next_ctx = segments[start_idx + batch_size : start_idx + batch_size + context_window]
        messages = build_ja_dub_messages(batch, prev_ctx, next_ctx)

        parsed_map: dict[int, dict[str, Any]] = {}
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                raw = call_lm_studio_no_think(
                    lm_base_url=lm_base_url,
                    model=lm_model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=4096,
                    timeout=300,
                )
                arr = extract_json_array(raw)
                for row in arr:
                    if isinstance(row, dict) and "id" in row:
                        parsed_map[int(row["id"])] = row
                if len(parsed_map) >= len(batch):
                    break
                missing = [int(x["id"]) for x in batch if int(x["id"]) not in parsed_map]
                log("translate", f"批次 {start_idx + 1}-{start_idx + len(batch)} 第 {attempt} 次缺少 id={missing}，重试中...")
            except Exception as exc:
                last_err = exc
                log("translate", f"批次 {start_idx + 1}-{start_idx + len(batch)} 第 {attempt} 次失败: {exc}")
                time.sleep(1.5 * attempt)

        if not parsed_map and last_err is not None:
            log("translate", f"批次失败，回退保留英文原文: {last_err}")

        for item in batch:
            sid = int(item["id"])
            row = parsed_map.get(sid) or {}
            ja = str(row.get("ja") or item["en"]).strip()
            ja_reading = str(row.get("ja_reading") or ja).strip()
            notes = str(row.get("notes") or "").strip()
            dur = round(max(0.1, float(item["end"]) - float(item["start"])), 3)
            results.append(
                {
                    "id": sid,
                    "start": round(float(item["start"]), 3),
                    "end": round(float(item["end"]), 3),
                    "target_dur": dur,
                    "en": str(item["en"]).strip(),
                    "ja": ja,
                    "ja_reading": ja_reading,
                    "ja_char_len": len(re.sub(r"\s+", "", ja)),
                    "notes": notes,
                }
            )
        log("translate", f"已翻译 {min(start_idx + batch_size, total)}/{total} 段")
    return results


def _load_zh_map(output_dir: Path) -> dict[int, str]:
    b_path = output_dir / "bilingual.json"
    if not b_path.is_file():
        return {}
    try:
        data = json.loads(b_path.read_text(encoding="utf-8"))
        items = data.get("segments") if isinstance(data, dict) else data
        return {int(x["id"]): str(x.get("zh") or "").strip() for x in (items or []) if isinstance(x, dict) and "id" in x}
    except Exception:
        return {}


def write_ja_subtitle_artifacts(
    dub_items: list[dict[str, Any]],
    dub_json_path: Path,
    srt_path: Path,
    ass_path: Path,
    width: int,
    height: int,
    meta: dict[str, Any],
    style: dict[str, Any] | None = None,
    subtitle_lang: str = "ja_en",
) -> None:
    payload = {**meta, "subtitle_lang": subtitle_lang, "segments": dub_items}
    dub_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if subtitle_lang == "none":
        log("subtitle", "字幕语言设为 none，跳过字幕文件写入")
        return

    zh_map = _load_zh_map(dub_json_path.parent) if subtitle_lang in ("zh_en", "zh") else {}
    ja_map: dict[int, str] = {}
    if subtitle_lang in ("ja_en", "ja"):
        ja_p = dub_json_path.parent / "dub_ja.json"
        if ja_p.is_file():
            try:
                jd = json.loads(ja_p.read_text(encoding="utf-8"))
                ja_map = {int(x["id"]): str(x.get("ja") or "").strip() for x in (jd.get("segments") or []) if isinstance(x, dict) and "id" in x}
            except Exception:
                pass
    mapped = []
    for item in dub_items:
        sid = int(item["id"])
        en_txt = str(item.get("en") or "").strip()
        ja_txt = str(item.get("ja") or "").strip() or ja_map.get(sid, "")
        zh_txt = zh_map.get(sid) or str(item.get("zh") or "").strip() or en_txt
        if subtitle_lang == "ja_en":
            top, bot = ja_txt, en_txt
        elif subtitle_lang == "zh_en":
            top, bot = zh_txt, en_txt
        elif subtitle_lang == "ja":
            top, bot = ja_txt, ""
        elif subtitle_lang == "zh":
            top, bot = zh_txt, ""
        elif subtitle_lang == "en":
            top, bot = "", en_txt
        else:
            top, bot = ja_txt, en_txt
        mapped.append({"id": sid, "start": item["start"], "end": item["end"], "zh": top, "en": bot})

    compact_items = split_bilingual_items(
        mapped,
        max_zh_units=20.0,
        max_en_chars=64,
        max_duration=4.8,
    )
    default_font = "PingFang SC" if subtitle_lang in ("zh_en", "zh") else "Hiragino Sans"
    write_bilingual_srt(compact_items, srt_path)
    write_bilingual_ass(
        compact_items,
        ass_path,
        width=width,
        height=height,
        font_name=default_font,
        karaoke_mode="phrase",
        box_style="box",
        style=style,
    )
    log("subtitle", f"已生成字幕 ({subtitle_lang})：切分为 {len(compact_items)} 条紧凑短句（原 {len(mapped)} 段）")


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate > 0 else 0.0


def build_atempo_filter(speed: float) -> str:
    """Build chained ffmpeg atempo filters for arbitrary positive speed."""
    remaining = max(0.5, min(4.0, speed))
    parts: list[str] = []
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def fit_segment_wav_to_slot(
    src_wav: Path,
    dst_wav: Path,
    max_slot: float,
    max_tempo: float,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    """Trim silence and optionally speed up audio (up to max_tempo) to avoid overlap."""
    raw_dur = get_wav_duration(src_wav)
    if raw_dur <= max_slot or max_slot <= 0.2:
        dst_wav.write_bytes(src_wav.read_bytes())
        return {
            "raw_dur": round(raw_dur, 3),
            "final_dur": round(raw_dur, 3),
            "tempo": 1.0,
            "trimmed": False,
            "overflow_sec": round(max(0.0, raw_dur - max_slot), 3),
        }

    # Step 1: Trim leading/trailing silence conservatively.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        trimmed_wav = Path(tmp.name)
    try:
        trim_filter = (
            "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,"
            "areverse,"
            "silenceremove=start_periods=1:start_duration=0.08:start_threshold=-42dB,"
            "areverse"
        )
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_wav),
                "-af",
                trim_filter,
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(trimmed_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        work_wav = trimmed_wav if (proc.returncode == 0 and trimmed_wav.exists() and trimmed_wav.stat().st_size > 100) else src_wav
        trimmed_dur = get_wav_duration(work_wav)
        was_trimmed = trimmed_dur + 0.03 < raw_dur

        if trimmed_dur <= max_slot:
            dst_wav.write_bytes(work_wav.read_bytes())
            return {
                "raw_dur": round(raw_dur, 3),
                "final_dur": round(trimmed_dur, 3),
                "tempo": 1.0,
                "trimmed": was_trimmed,
                "overflow_sec": 0.0,
            }

        # Step 2: Controlled speedup capped at max_tempo.
        needed_tempo = trimmed_dur / max(0.2, max_slot)
        applied_tempo = min(needed_tempo, max_tempo)
        af = build_atempo_filter(applied_tempo)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(work_wav),
                "-af",
                af,
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(dst_wav),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        final_dur = get_wav_duration(dst_wav)
        return {
            "raw_dur": round(raw_dur, 3),
            "final_dur": round(final_dur, 3),
            "tempo": round(applied_tempo, 3),
            "trimmed": was_trimmed,
            "overflow_sec": round(max(0.0, final_dur - max_slot), 3),
        }
    finally:
        trimmed_wav.unlink(missing_ok=True)


def assemble_timeline_wav(
    segments_info: list[dict[str, Any]],
    total_duration: float,
    out_wav: Path,
    sample_rate: int = 24000,
) -> None:
    """Place PCM s16le mono 24kHz segments onto exact start timestamps with clipping protection."""
    last_end = max(
        [total_duration]
        + [float(item["start"]) + float(item.get("final_dur", 0.0)) for item in segments_info]
    )
    total_samples = max(sample_rate, int(round(last_end * sample_rate)))
    canvas = array.array("i", [0]) * total_samples

    for item in segments_info:
        wav_path = Path(item["fitted_wav"])
        if not wav_path.is_file():
            continue
        start_sample = max(0, int(round(float(item["start"]) * sample_rate)))
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        samples = array.array("h")
        samples.frombytes(frames)
        if sys.byteorder != "little":
            samples.byteswap()
        end_sample = min(total_samples, start_sample + len(samples))
        for i in range(end_sample - start_sample):
            canvas[start_sample + i] += samples[i]

    pcm = array.array("h", (max(-32768, min(32767, v)) for v in canvas))
    if sys.byteorder != "little":
        pcm.byteswap()

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def mux_multitrack_mkv(
    video_path: Path,
    ja_audio_wav: Path,
    bilingual_ass: Path,
    out_mkv: Path,
    ffmpeg_bin: str,
) -> None:
    """Mux video stream copy + original EN audio + JA dub audio + styled ASS soft subtitle."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(video_path),
        "-i",
        str(ja_audio_wav),
        "-i",
        str(bilingual_ass),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-c:v",
        "copy",
        "-c:a:0",
        "copy",
        "-c:a:1",
        "aac",
        "-b:a:1",
        "192k",
        "-ar:a:1",
        "48000",
        "-c:s",
        "copy",
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:a:0",
        "title=English (Original)",
        "-disposition:a:0",
        "0",
        "-metadata:s:a:1",
        "language=jpn",
        "-metadata:s:a:1",
        "title=Japanese (Dub)",
        "-disposition:a:1",
        "default",
        "-metadata:s:s:0",
        "language=jpn",
        "-metadata:s:s:0",
        "title=Japanese / English (Styled ASS)",
        "-disposition:s:0",
        "default",
        str(out_mkv),
    ]
    run_cmd(cmd)
    log("mux", f"已封装多音轨 MKV（含圆角底板 ASS 软字幕）: {out_mkv}")


def burn_ja_hardsub_mp4(
    video_path: Path,
    ja_audio_wav: Path,
    bilingual_ass: Path,
    out_mp4: Path,
    libass_ffmpeg_bin: str,
) -> None:
    """Burn styled ASS subtitles onto video with Japanese dub audio (browser-ready MP4)."""
    escaped_ass = escape_ffmpeg_filter_path(bilingual_ass)
    cmd = [
        libass_ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(video_path),
        "-i",
        str(ja_audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        f"ass={escaped_ass}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_mp4),
    ]
    run_cmd(cmd)
    log("hardsub", f"已生成浏览器可直接播放的硬字幕 MP4: {out_mp4}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reuse transcript.json and generate Japanese dub + bilingual subtitles + multitrack MKV."
    )
    p.add_argument("--transcript", default=DEFAULT_TRANSCRIPT, help="现有英文 transcript.json 路径")
    p.add_argument("--source-audio", default=DEFAULT_AUDIO_WAV, help="用于裁剪临时参考音色的源 WAV")
    p.add_argument("--video", default=DEFAULT_VIDEO, help="原视频路径")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="输出目录")
    p.add_argument("--ffmpeg-bin", default=None, help="手动指定 ffmpeg-full 路径")

    # LM Studio
    p.add_argument("--lm-url", default=DEFAULT_LM_URL, help="LM Studio OpenAI-compatible URL")
    p.add_argument("--lm-model", default=DEFAULT_LM_MODEL, help="LM Studio 模型名")
    p.add_argument("--batch-size", type=int, default=10, help="每次翻译的字幕段数")

    # Voice & TTS
    p.add_argument("--voice-registry", default=DEFAULT_VOICE_REGISTRY, help="voice_id 注册表 JSON")
    p.add_argument("--voice-id", default="", help="使用 registry.json 中登记的 voice_id")
    p.add_argument("--voice-ref", default="", help="直接指定参考音色 WAV（优先于 --voice-id）")
    p.add_argument(
        "--tts-backend",
        choices=["indextts_http", "indextts_mlx_cli", "macos_say", "dry_run"],
        default=DEFAULT_TTS_BACKEND,
        help="TTS 后端（默认 indextts_http，支持兜底切换）",
    )
    p.add_argument("--tts-url", default=DEFAULT_TTS_URL, help="IndexTTS HTTP 服务地址")
    p.add_argument("--indextts-dir", default=DEFAULT_INDEXTTS_DIR, help="mlx-indextts 仓库路径")
    p.add_argument("--indextts-model", default=DEFAULT_INDEXTTS_MODEL, help="IndexTTS-2.5 MLX 模型路径")
    p.add_argument("--target-lang", default="ja", help="目标配音语言代码（如 ja/zh/en）")
    p.add_argument("--subtitle-lang", choices=["auto", "ja_en", "zh_en", "ja", "zh", "en", "none"], default="auto", help="字幕语言组合（默认随 target-lang 自动选择）")
    p.add_argument("--speed-scale", type=float, default=1.0, help="基础语速倍率")
    p.add_argument("--use-reading", action="store_true", help="优先送入 ja_reading 字段给 TTS")
    p.add_argument("--max-tempo", type=float, default=1.35, help="超时段允许的最大 atempo 加速倍率")
    p.add_argument("--min-free-gb", type=float, default=10.0, help="合成前建议最低可用内存 (GiB)")
    p.add_argument("--tts-timeout", type=int, default=180, help="单段 TTS 请求超时秒数")

    # Execution control
    p.add_argument("--clip-seconds", type=float, default=0.0, help="仅处理前 N 秒片段（冒烟测试）")
    p.add_argument("--max-segments", type=int, default=0, help="仅处理前 N 段字幕（冒烟测试）")
    p.add_argument("--resume", action="store_true", help="复用已生成的 dub_ja.json / ref_voice / 单段 wav")
    p.add_argument("--dry-run", action="store_true", help="不调用真实 TTS，生成占位静音并做时长/封装校验")
    p.add_argument("--skip-lecture", action="store_true", help="跳过 lecture_ja.md 生成")
    p.add_argument("--skip-tts", action="store_true", help="仅完成翻译/字幕/讲义，跳过 TTS 与 MKV 封装")
    p.add_argument("--skip-mux", action="store_true", help="跳过最终 MKV 封装")
    p.add_argument("--status-file", default="", help="可选：写入 JSON 任务状态的文件路径（Web UI 钩子）")
    return p


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    status_file = Path(args.status_file).expanduser() if args.status_file else (out_dir / "dub_status.json")
    reporter = StatusReporter(status_file=status_file)

    try:
        ffmpeg_bin, libass_bin, ffprobe_bin = detect_ffmpeg_tools(args.ffmpeg_bin)
        video_path = Path(args.video).expanduser()
        transcript_path = Path(args.transcript).expanduser()
        source_audio_path = Path(args.source_audio).expanduser()

        if not transcript_path.is_file():
            raise FileNotFoundError(f"未找到现有 transcript.json: {transcript_path}")
        if not video_path.is_file():
            raise FileNotFoundError(f"未找到原视频: {video_path}")

        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
        segments: list[dict[str, Any]] = list(transcript.get("segments") or [])
        total_duration = float(transcript.get("duration") or 0.0)
        if not segments:
            raise ValueError("transcript.json 中没有 segments")

        if args.clip_seconds > 0:
            segments = [s for s in segments if float(s["start"]) < args.clip_seconds]
            total_duration = min(total_duration, args.clip_seconds)
        if args.max_segments > 0:
            segments = segments[: args.max_segments]
            if segments:
                total_duration = max(float(segments[-1]["end"]) + 0.5, 1.0)

        width, height, vid_dur = get_video_geometry_and_duration(probe_media(ffprobe_bin, video_path))
        if total_duration <= 0:
            total_duration = vid_dur

        log(
            "init",
            f"复用 transcript.json（共 {len(segments)} 段，时长 {total_duration:.2f}s，分辨率 {width}x{height}），禁止重跑 ASR。",
        )

        # Stage 0: Extract temporary reference voice clip
        ref_voice_default = out_dir / "ref_voice_temp.wav"
        if source_audio_path.is_file() and not args.voice_ref:
            reporter.emit("ref_voice", 0.05, "Extracting clean 8s reference voice clip")
            extract_ref_voice_wav(
                source_audio_path,
                ref_voice_default,
                ffmpeg_bin=ffmpeg_bin,
                target_dur=8.0,
                resume=args.resume,
            )

        voice_id, ref_voice_path, reg_speed = resolve_voice_ref(
            voice_ref_arg=args.voice_ref,
            voice_id_arg=args.voice_id,
            registry_path=Path(args.voice_registry).expanduser(),
            default_ref_wav=ref_voice_default,
        )
        eff_speed = args.speed_scale if args.speed_scale != 1.0 else reg_speed
        log("voice", f"voice_id={voice_id}, ref_wav={ref_voice_path}, speed_scale={eff_speed}")

        # Language-scoped output paths (prevents ZH/JA/EN runs from clobbering each other)
        lang_tag = args.target_lang if args.target_lang in ("ja", "zh", "en") else "ja"
        dub_json_path = out_dir / f"dub_{lang_tag}.json"
        srt_path = out_dir / f"bilingual_en_{lang_tag}.srt"
        ass_path = out_dir / f"bilingual_en_{lang_tag}.ass"
        lecture_path = out_dir / f"lecture_{lang_tag}.md"
        audio_ja_path = out_dir / f"audio_{lang_tag}.wav"
        seg_dir = out_dir / f"tts_segments_{lang_tag}"
        out_mkv = out_dir / f"{video_path.stem}.{lang_tag}.mkv"
        out_hardsub_mp4 = out_dir / f"{video_path.stem}.{lang_tag}.hardsub.mp4"
        style_json_path = out_dir / "subtitle_style.json"
        style_cfg = json.loads(style_json_path.read_text(encoding="utf-8")) if style_json_path.is_file() else None
        eff_sub_lang = args.subtitle_lang if args.subtitle_lang != "auto" else ("zh_en" if args.target_lang == "zh" else "en" if args.target_lang == "en" else "ja_en")
        log("subtitle", f"视频讲解语言={args.target_lang}，字幕语言={eff_sub_lang}")
        if style_cfg:
            log("style", f"已加载字幕样式预设: {style_json_path}")

        # Stage 1: Prepare dub script for target_lang (reuse bilingual.json for zh when available)
        reporter.emit("translate", 0.15, f"Preparing {lang_tag} dub script")
        if args.resume and dub_json_path.is_file() and dub_json_path.stat().st_size > 20:
            existing_dub = json.loads(dub_json_path.read_text(encoding="utf-8"))
            dub_items = list(existing_dub.get("segments") or [])
            if args.max_segments > 0:
                dub_items = dub_items[: args.max_segments]
            if args.clip_seconds > 0:
                dub_items = [x for x in dub_items if float(x["start"]) < args.clip_seconds]
            log("translate", f"复用已有 {dub_json_path.name}（{len(dub_items)} 段）")
        elif lang_tag == "zh" and (out_dir / "bilingual.json").is_file():
            zh_map = _load_zh_map(out_dir)
            dub_items = []
            for item in segments:
                sid = int(item["id"])
                en_txt = str(item["en"]).strip()
                zh_txt = zh_map.get(sid) or en_txt
                dub_items.append(
                    {
                        "id": sid,
                        "start": round(float(item["start"]), 3),
                        "end": round(float(item["end"]), 3),
                        "target_dur": round(max(0.1, float(item["end"]) - float(item["start"])), 3),
                        "en": en_txt,
                        "zh": zh_txt,
                        "ja": "",
                        "ja_reading": "",
                        "notes": "reused from bilingual.json",
                    }
                )
            write_ja_subtitle_artifacts(
                dub_items=dub_items,
                dub_json_path=dub_json_path,
                srt_path=srt_path,
                ass_path=ass_path,
                width=width,
                height=height,
                meta={
                    "source_transcript": str(transcript_path),
                    "source_language": transcript.get("language", "en"),
                    "target_language": lang_tag,
                    "lm_model": args.lm_model,
                    "duration": round(total_duration, 3),
                    "voice_id": voice_id,
                    "voice_ref": str(ref_voice_path),
                },
                style=style_cfg,
                subtitle_lang=eff_sub_lang,
            )
            log("translate", f"已直接复用现有 output/bilingual.json 生成中文配音稿（{len(dub_items)} 段，无需等待 LM Studio）")
        elif lang_tag == "en":
            dub_items = [
                {
                    "id": int(item["id"]),
                    "start": round(float(item["start"]), 3),
                    "end": round(float(item["end"]), 3),
                    "target_dur": round(max(0.1, float(item["end"]) - float(item["start"])), 3),
                    "en": str(item["en"]).strip(),
                    "zh": "",
                    "ja": "",
                    "ja_reading": "",
                    "notes": "original english",
                }
                for item in segments
            ]
            write_ja_subtitle_artifacts(
                dub_items=dub_items,
                dub_json_path=dub_json_path,
                srt_path=srt_path,
                ass_path=ass_path,
                width=width,
                height=height,
                meta={
                    "source_transcript": str(transcript_path),
                    "source_language": transcript.get("language", "en"),
                    "target_language": lang_tag,
                    "duration": round(total_duration, 3),
                    "voice_id": voice_id,
                    "voice_ref": str(ref_voice_path),
                },
                style=style_cfg,
                subtitle_lang=eff_sub_lang,
            )
        else:
            dub_items = translate_segments_to_ja(
                segments=segments,
                lm_base_url=args.lm_url,
                lm_model=args.lm_model,
                batch_size=args.batch_size,
            )
            write_ja_subtitle_artifacts(
                dub_items=dub_items,
                dub_json_path=dub_json_path,
                srt_path=srt_path,
                ass_path=ass_path,
                width=width,
                height=height,
                meta={
                    "source_transcript": str(transcript_path),
                    "source_language": transcript.get("language", "en"),
                    "target_language": args.target_lang,
                    "lm_model": args.lm_model,
                    "duration": round(total_duration, 3),
                    "voice_id": voice_id,
                    "voice_ref": str(ref_voice_path),
                },
                style=style_cfg,
                subtitle_lang=eff_sub_lang,
            )
            log("translate", f"已落盘: {dub_json_path}, {srt_path}, {ass_path}")

        # Always refresh SRT/ASS with compact splitting & latest style preset even on --resume
        if args.resume:
            write_ja_subtitle_artifacts(
                dub_items=dub_items,
                dub_json_path=dub_json_path,
                srt_path=srt_path,
                ass_path=ass_path,
                width=width,
                height=height,
                meta={
                    "source_transcript": str(transcript_path),
                    "source_language": transcript.get("language", "en"),
                    "target_language": args.target_lang,
                    "lm_model": args.lm_model,
                    "duration": round(total_duration, 3),
                    "voice_id": voice_id,
                    "voice_ref": str(ref_voice_path),
                },
                style=style_cfg,
                subtitle_lang=eff_sub_lang,
            )

        # Stage 1b: Japanese lecture Markdown (strictly after translation, still on LM Studio)
        if not args.skip_lecture:
            if args.resume and lecture_path.is_file() and lecture_path.stat().st_size > 100:
                log("lecture", f"复用已有 lecture_ja.md: {lecture_path}")
            else:
                reporter.emit("lecture", 0.38, "Generating Japanese lecture Markdown")
                msgs = build_ja_lecture_messages(video_path.stem, total_duration, dub_items)
                lecture_md = call_lm_studio_no_think(
                    lm_base_url=args.lm_url,
                    model=args.lm_model,
                    messages=msgs,
                    temperature=0.25,
                    max_tokens=8192,
                    timeout=300,
                )
                lecture_path.write_text(lecture_md.strip() + "\n", encoding="utf-8")
                log("lecture", f"已生成讲义: {lecture_path}")

        if args.skip_tts:
            reporter.emit("done", 1.0, "Completed translation/subtitles/lecture (TTS skipped)")
            log("done", "已完成翻译/字幕/讲义，按 --skip-tts 跳过配音与封装。")
            return 0

        # Stage 2: Memory check & TTS synthesis (strictly serial after LM Studio finishes)
        mem = get_macos_memory_headroom_gb()
        log(
            "memory",
            f"合成前内存检查: free={mem['free_gb']} GiB, reclaimable={mem['reclaimable_gb']} GiB, "
            f"active+wired={mem['used_active_wired_gb']} GiB",
        )
        if 0 <= mem["reclaimable_gb"] < args.min_free_gb:
            log(
                "memory",
                f"警告：当前可回收内存 {mem['reclaimable_gb']} GiB 低于建议阈值 {args.min_free_gb} GiB，"
                "如在本机运行 LM Studio 请先卸载模型后再执行 IndexTTS。",
            )

        eff_backend = "dry_run" if args.dry_run else args.tts_backend
        tts_cfg = TTSConfig(
            backend=eff_backend,
            tts_url=args.tts_url,
            voice_ref=str(ref_voice_path),
            target_lang=args.target_lang,
            speed_scale=eff_speed,
            timeout=args.tts_timeout,
            indextts_dir=args.indextts_dir,
            indextts_model=args.indextts_model,
            ffmpeg_bin=ffmpeg_bin,
        )
        tts = UnifiedTTSClient(tts_cfg)
        ok, detail = tts.health_check()
        log("tts_check", f"backend={eff_backend}, ready={ok}, detail={detail}")
        if not ok:
            reporter.emit("error", 0.45, f"TTS backend not ready: {detail}")
            log("tts_check", "提示：若 IndexTTS 尚未启动/下载权重，可加 --dry-run 或 --tts-backend macos_say 先跑通链路。")
            return 2

        seg_dir.mkdir(parents=True, exist_ok=True)
        fitted_dir = seg_dir / "fitted"
        fitted_dir.mkdir(parents=True, exist_ok=True)

        # Invalidate cached segment WAVs if voice_id, voice_ref, backend, or target_lang changed
        cache_meta_path = seg_dir / "cache_meta.json"
        desired_meta = {
            "target_lang": lang_tag,
            "tts_backend": eff_backend,
            "voice_id": voice_id,
            "voice_ref": str(ref_voice_path),
            "speed_scale": round(eff_speed, 3),
        }
        allow_wav_reuse = False
        if args.resume and cache_meta_path.is_file():
            try:
                old_meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
                allow_wav_reuse = (old_meta == desired_meta)
            except Exception:
                allow_wav_reuse = False
        if args.resume and not allow_wav_reuse:
            log("tts_cache", f"检测到声线/语言/后端变化（目标: lang={lang_tag}, voice={voice_id}, backend={eff_backend}），将重新合成全部语音段（保留已翻译文本）。")
        cache_meta_path.write_text(json.dumps(desired_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        reporter.emit("tts_synth", 0.50, f"Synthesizing {len(dub_items)} segments ({lang_tag}, voice={voice_id}) with {eff_backend}")
        overflow_warnings: list[dict[str, Any]] = []
        assembled_items: list[dict[str, Any]] = []

        for idx, item in enumerate(dub_items):
            sid = int(item["id"])
            raw_wav = seg_dir / f"seg_{sid:04d}.wav"
            fit_wav = fitted_dir / f"seg_{sid:04d}.wav"
            if lang_tag == "zh":
                text_for_tts = str(item.get("zh") or item.get("en") or "").strip()
            elif lang_tag == "en":
                text_for_tts = str(item.get("en") or "").strip()
            else:
                text_for_tts = (item.get("ja_reading") if args.use_reading else item.get("ja")) or str(item.get("ja") or item.get("en") or "").strip()

            if not (allow_wav_reuse and raw_wav.is_file() and raw_wav.stat().st_size > 200):
                tts.synthesize(
                    text=text_for_tts,
                    reading_hint=str(item.get("ja_reading") or ""),
                    output_wav=raw_wav,
                )

            next_start = float(dub_items[idx + 1]["start"]) if idx + 1 < len(dub_items) else total_duration
            max_slot = max(0.3, next_start - float(item["start"]) - 0.05)
            fit_info = fit_segment_wav_to_slot(
                src_wav=raw_wav,
                dst_wav=fit_wav,
                max_slot=max_slot,
                max_tempo=args.max_tempo,
                ffmpeg_bin=ffmpeg_bin,
            )
            if fit_info["tempo"] > 1.0 or fit_info["overflow_sec"] > 0.15:
                warn = {
                    "id": sid,
                    "start": item["start"],
                    "end": item["end"],
                    "max_slot": round(max_slot, 3),
                    **fit_info,
                }
                overflow_warnings.append(warn)
                log(
                    "tts_align",
                    f"告警 seg #{sid:02d}: raw={fit_info['raw_dur']}s > slot={max_slot:.2f}s -> "
                    f"tempo={fit_info['tempo']}x, final={fit_info['final_dur']}s, overflow={fit_info['overflow_sec']}s",
                )

            merged = {**item, "raw_wav": str(raw_wav), "fitted_wav": str(fit_wav), **fit_info}
            assembled_items.append(merged)

            prog = 0.50 + 0.35 * ((idx + 1) / max(1, len(dub_items)))
            reporter.emit(
                "tts_synth",
                prog,
                f"Synthesized {idx + 1}/{len(dub_items)} segments",
                {"backend": eff_backend, "warnings": len(overflow_warnings)},
            )

        # Save alignment diagnostics back into dub_ja.json
        dub_payload = {
            "source_transcript": str(transcript_path),
            "source_language": transcript.get("language", "en"),
            "target_language": args.target_lang,
            "lm_model": args.lm_model,
            "tts_backend": eff_backend,
            "voice_id": voice_id,
            "voice_ref": str(ref_voice_path),
            "duration": round(total_duration, 3),
            "overflow_warnings_count": len(overflow_warnings),
            "segments": assembled_items,
        }
        dub_json_path.write_text(json.dumps(dub_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Assemble single timeline WAV
        reporter.emit("assemble", 0.88, "Assembling timeline audio_ja.wav")
        assemble_timeline_wav(assembled_items, total_duration=total_duration, out_wav=audio_ja_path)
        log("assemble", f"已拼接日语配音轨: {audio_ja_path} (时长 {get_wav_duration(audio_ja_path):.2f}s, 告警 {len(overflow_warnings)} 段)")

        # Stage 3: Multi-track MKV mux
        if not args.skip_mux:
            reporter.emit("mux", 0.94, "Muxing multitrack MKV with ffmpeg-full")
            mux_multitrack_mkv(
                video_path=video_path,
                ja_audio_wav=audio_ja_path,
                bilingual_ass=ass_path,
                out_mkv=out_mkv,
                ffmpeg_bin=ffmpeg_bin,
            )
            print_ffprobe_summary(ffprobe_bin, out_mkv)
            if libass_bin and eff_sub_lang != "none":
                reporter.emit("hardsub", 0.97, "Burning styled ASS subtitles into browser-ready MP4")
                burn_ja_hardsub_mp4(
                    video_path=video_path,
                    ja_audio_wav=audio_ja_path,
                    bilingual_ass=ass_path,
                    out_mp4=out_hardsub_mp4,
                    libass_ffmpeg_bin=libass_bin,
                )
                print_ffprobe_summary(ffprobe_bin, out_hardsub_mp4)

        reporter.emit(
            "done",
            1.0,
            "Dubbing pipeline finished",
            {
                "backend": eff_backend,
                "voice_id": voice_id,
                "overflow_warnings": len(overflow_warnings),
                "output_mkv": str(out_mkv) if not args.skip_mux else None,
            },
        )
        return 0
    except Exception as exc:
        reporter.emit("error", 0.0, str(exc))
        log("error", str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
