"""Unified TTS client for IndexTTS-2.5 (HTTP / MLX CLI) with graceful fallback backends.

Backends:
- indextts_http: Calls local IndexTTS HTTP wrapper (`POST /tts` returning audio/wav)
  or falls back to Gradio-style `/api/predict` if a Gradio URL is supplied.
- indextts_mlx_cli: Invokes `uv run mlx-indextts generate ...` directly inside `--indextts-dir`.
- macos_say: Built-in macOS `say` + `ffmpeg` conversion (smoke-test fallback before weights finish).
- dry_run: Generates silent placeholder WAV matching estimated speaking duration.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_TTS_URL = os.getenv("INDEXTTS_URL", "http://127.0.0.1:7860")
DEFAULT_TTS_BACKEND = os.getenv("TTS_BACKEND", "indextts_http")
DEFAULT_INDEXTTS_DIR = os.getenv("INDEXTTS_DIR", str(Path.home() / "mlx-indextts"))
DEFAULT_INDEXTTS_MODEL = os.getenv(
    "INDEXTTS_MODEL",
    str(Path.home() / "mlx-indextts" / "models" / "IndexTTS-2.5-mlx"),
)

MACOS_VOICES = {
    "ja": "Kyoko",
    "zh": "Tingting",
    "en": "Samantha",
}


def get_macos_memory_headroom_gb() -> dict[str, float]:
    """Read macOS vm_stat to estimate available unified memory headroom in GiB."""
    try:
        proc = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False)
        text = proc.stdout
        m_page = re.search(r"page size of (\d+) bytes", text)
        page_size = int(m_page.group(1)) if m_page else 16384

        def _pages(label: str) -> int:
            m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", text)
            return int(m.group(1)) if m else 0

        free_pages = _pages("Pages free")
        inactive_pages = _pages("Pages inactive")
        purgeable_pages = _pages("Pages purgeable")
        speculative_pages = _pages("Pages speculative")
        wired_pages = _pages("Pages wired down")
        active_pages = _pages("Pages active")

        gb = float(1024 ** 3)
        free_gb = (free_pages * page_size) / gb
        reclaimable_gb = ((free_pages + inactive_pages + purgeable_pages + speculative_pages) * page_size) / gb
        used_gb = ((active_pages + wired_pages) * page_size) / gb
        return {
            "free_gb": round(free_gb, 2),
            "reclaimable_gb": round(reclaimable_gb, 2),
            "used_active_wired_gb": round(used_gb, 2),
        }
    except Exception:
        return {"free_gb": -1.0, "reclaimable_gb": -1.0, "used_active_wired_gb": -1.0}


def estimate_ja_duration(text: str, target_lang: str = "ja", speed_scale: float = 1.0) -> float:
    """Rough duration estimate used only in dry-run mode."""
    clean = re.sub(r"\s+", "", text)
    if target_lang == "ja":
        cps = 6.2
    elif target_lang == "zh":
        cps = 4.5
    else:
        cps = 12.0
    dur = max(0.8, len(clean) / max(0.5, cps * speed_scale))
    return round(dur, 3)


def normalize_wav_to_24k_mono(src: Path, dst: Path, ffmpeg_bin: str) -> None:
    """Convert any audio file to 24kHz mono PCM s16le WAV."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 音频转换失败: {proc.stderr.strip()}")


@dataclass
class TTSConfig:
    backend: str = DEFAULT_TTS_BACKEND
    tts_url: str = DEFAULT_TTS_URL
    voice_ref: str = ""
    target_lang: str = "ja"
    speed_scale: float = 1.0
    timeout: int = 180
    indextts_dir: str = DEFAULT_INDEXTTS_DIR
    indextts_model: str = DEFAULT_INDEXTTS_MODEL
    ffmpeg_bin: str = "ffmpeg"
    macos_voice: str = ""
    sample_rate: int = 24000


class UnifiedTTSClient:
    """Single interface over IndexTTS HTTP, IndexTTS MLX CLI, macOS say, and dry-run."""

    def __init__(self, config: TTSConfig) -> None:
        self.cfg = config

    def health_check(self) -> tuple[bool, str]:
        backend = self.cfg.backend
        if backend == "dry_run":
            return True, "dry_run backend ready"
        if backend == "macos_say":
            voice = self.cfg.macos_voice or MACOS_VOICES.get(self.cfg.target_lang, "Kyoko")
            return True, f"macos_say ready (voice={voice})"
        if backend == "indextts_mlx_cli":
            repo = Path(self.cfg.indextts_dir)
            model = Path(self.cfg.indextts_model)
            ok = repo.is_dir() and model.exists()
            return ok, f"repo={repo} (exists={repo.is_dir()}), model={model} (exists={model.exists()})"
        if backend == "indextts_http":
            url = f"{self.cfg.tts_url.rstrip('/')}/health"
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    return resp.status == 200, f"HTTP {resp.status}: {body[:160]}"
            except Exception as exc:
                return False, f"无法连接 {url}: {exc}"
        return False, f"未知 TTS backend: {backend}"

    def synthesize(
        self,
        text: str,
        output_wav: Path,
        *,
        reading_hint: str = "",
        speed_scale: float | None = None,
        voice_ref: str | None = None,
        target_lang: str | None = None,
    ) -> dict[str, Any]:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        eff_speed = float(speed_scale if speed_scale is not None else self.cfg.speed_scale)
        eff_voice = str(voice_ref if voice_ref is not None else self.cfg.voice_ref)
        eff_lang = str(target_lang if target_lang is not None else self.cfg.target_lang)
        synth_text = text.strip()
        backend = self.cfg.backend

        if backend == "dry_run":
            dur = estimate_ja_duration(synth_text, target_lang=eff_lang, speed_scale=eff_speed)
            cmd = [
                self.cfg.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r={self.cfg.sample_rate}:cl=mono",
                "-t",
                f"{dur:.3f}",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"dry_run 生成占位音频失败: {proc.stderr.strip()}")
            return {"backend": backend, "estimated_dur": dur, "voice_ref": eff_voice}

        if backend == "indextts_http":
            return self._synthesize_http(
                text=synth_text,
                reading_hint=reading_hint,
                output_wav=output_wav,
                voice_ref=eff_voice,
                target_lang=eff_lang,
                speed_scale=eff_speed,
            )

        if backend == "indextts_mlx_cli":
            return self._synthesize_mlx_cli(
                text=synth_text,
                output_wav=output_wav,
                voice_ref=eff_voice,
                target_lang=eff_lang,
                speed_scale=eff_speed,
            )

        if backend == "macos_say":
            return self._synthesize_macos_say(
                text=synth_text,
                output_wav=output_wav,
                target_lang=eff_lang,
                speed_scale=eff_speed,
            )

        raise ValueError(f"不支持的 TTS backend: {backend}")

    def _synthesize_http(
        self,
        text: str,
        reading_hint: str,
        output_wav: Path,
        voice_ref: str,
        target_lang: str,
        speed_scale: float,
    ) -> dict[str, Any]:
        base = self.cfg.tts_url.rstrip("/")
        url = f"{base}/tts"
        payload = {
            "text": text,
            "reading_hint": reading_hint,
            "voice_ref": voice_ref,
            "target_lang": target_lang,
            "speed_scale": speed_scale,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                raw = resp.read()
            if "application/json" in ctype:
                data = json.loads(raw.decode("utf-8"))
                if data.get("audio_base64"):
                    tmp_path.write_bytes(base64.b64decode(data["audio_base64"]))
                elif data.get("audio_path") and Path(data["audio_path"]).is_file():
                    tmp_path.write_bytes(Path(data["audio_path"]).read_bytes())
                else:
                    raise RuntimeError(f"TTS HTTP 返回 JSON 缺少音频数据: {str(data)[:240]}")
            else:
                tmp_path.write_bytes(raw)
            normalize_wav_to_24k_mono(tmp_path, output_wav, self.cfg.ffmpeg_bin)
            return {"backend": "indextts_http", "url": url, "voice_ref": voice_ref}
        finally:
            tmp_path.unlink(missing_ok=True)

    def _synthesize_mlx_cli(
        self,
        text: str,
        output_wav: Path,
        voice_ref: str,
        target_lang: str,
        speed_scale: float,
    ) -> dict[str, Any]:
        if not voice_ref or not Path(voice_ref).is_file():
            raise FileNotFoundError(f"IndexTTS 参考音色不存在: {voice_ref}")
        repo = Path(self.cfg.indextts_dir)
        model = Path(self.cfg.indextts_model)
        if not repo.is_dir():
            raise FileNotFoundError(f"未找到 mlx-indextts 仓库目录: {repo}")
        if not model.exists():
            raise FileNotFoundError(f"未找到 IndexTTS-2.5 MLX 模型目录: {model}")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            dur_factor = max(0.6, min(1.6, 1.0 / max(0.5, speed_scale)))
            venv_bin = repo / ".venv" / "bin" / "index-tts-2.5-mlx"
            cmd_prefix = [str(venv_bin)] if venv_bin.is_file() else ["index-tts-2.5-mlx"]
            lang = target_lang if target_lang in ("zh", "en", "ja", "yue") else "ja"
            cmd = [
                *cmd_prefix,
                "synth",
                "--model-dir",
                str(model),
                "--ref",
                voice_ref,
                "--text",
                text,
                "--lang",
                lang,
                "--duration-factor",
                f"{dur_factor:.3f}",
                "--out",
                str(tmp_path),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=self.cfg.timeout,
                check=False,
            )
            if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
                raise RuntimeError(
                    f"mlx-indextts 合成失败 (rc={proc.returncode}): {proc.stderr.strip()[-400:]}"
                )
            normalize_wav_to_24k_mono(tmp_path, output_wav, self.cfg.ffmpeg_bin)
            return {"backend": "indextts_mlx_cli", "model": str(model), "voice_ref": voice_ref}
        finally:
            tmp_path.unlink(missing_ok=True)

    def _synthesize_macos_say(
        self,
        text: str,
        output_wav: Path,
        target_lang: str,
        speed_scale: float,
    ) -> dict[str, Any]:
        voice = self.cfg.macos_voice or MACOS_VOICES.get(target_lang, "Kyoko")
        # macOS say default rate for Kyoko is ~180 wpm.
        rate = max(120, min(320, int(round(180 * speed_scale))))
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tmp:
            tmp_aiff = Path(tmp.name)
        try:
            proc = subprocess.run(
                ["say", "-v", voice, "-r", str(rate), "-o", str(tmp_aiff), text],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"macOS say 失败: {proc.stderr.strip()}")
            normalize_wav_to_24k_mono(tmp_aiff, output_wav, self.cfg.ffmpeg_bin)
            return {"backend": "macos_say", "voice": voice, "rate": rate}
        finally:
            tmp_aiff.unlink(missing_ok=True)
