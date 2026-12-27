#!/usr/bin/env python3
"""VideoDub Studio — Zero-dependency local Web UI backend (Python stdlib).

Integrates:
- Service lifecycle controls for local IndexTTS-2.5 HTTP server (Start / Stop / Health / Logs)
- Health checks for LM Studio, ffmpeg-full (libass), and macOS unified memory headroom
- Native macOS Finder file/directory picker (`osascript`) & reveal-in-Finder
- Video metadata probe (`ffprobe`) & single-frame extraction for live subtitle preview
- Strictly serial job execution (`dub_from_transcript.py` / `pipeline.py`) with log streaming
- Voice registry inspection (`~/video_pipeline/voices/registry.json`)
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import mimetypes
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WEB_DIR = SCRIPT_DIR / "web"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pipeline import (
    DEFAULT_LM_MODEL,
    DEFAULT_LM_URL,
    DEFAULT_OUTPUT_DIR,
    detect_ffmpeg_tools,
    normalize_lm_base_url,
    probe_media,
)
from tts_client import (
    DEFAULT_INDEXTTS_DIR,
    DEFAULT_INDEXTTS_MODEL,
    DEFAULT_TTS_URL,
    get_macos_memory_headroom_gb,
)

DEFAULT_VIDEO = "/Users/lizhiwen/Documents/Develop/vedio-en2zh/Hotel Brain_US Market Concept Overview.mp4"
VOICE_REGISTRY = SCRIPT_DIR / "voices" / "registry.json"


class ManagedProcess:
    """Thread-safe subprocess manager with ring-buffer log capture."""

    def __init__(self, name: str, max_lines: int = 200) -> None:
        self.name = name
        self.proc: subprocess.Popen[str] | None = None
        self.logs: collections.deque[str] = collections.deque(maxlen=max_lines)
        self.lock = threading.Lock()
        self.started_at: float | None = None
        self.last_exit_code: int | None = None
        self.cmd_str: str = ""

    def is_running(self) -> bool:
        with self.lock:
            return self.proc is not None and self.proc.poll() is None

    def start(self, cmd: list[str], cwd: Path | None = None) -> tuple[bool, str]:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, f"{self.name} is already running (pid={self.proc.pid})"
            self.logs.clear()
            self.last_exit_code = None
            self.cmd_str = " ".join(cmd)
            self.logs.append(f"[{time.strftime('%H:%M:%S')}] Starting: {self.cmd_str}")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd) if cwd else None,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as exc:
                self.logs.append(f"[{time.strftime('%H:%M:%S')}] Failed to start: {exc}")
                return False, str(exc)
            self.proc = proc
            self.started_at = time.time()

        t = threading.Thread(target=self._reader, args=(proc,), daemon=True)
        t.start()
        return True, f"started pid={proc.pid}"

    def _reader(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.rstrip("\r\n")
            if clean:
                with self.lock:
                    self.logs.append(clean)
        code = proc.wait()
        with self.lock:
            self.last_exit_code = code
            self.logs.append(f"[{time.strftime('%H:%M:%S')}] Process exited with code {code}")

    def stop(self, timeout: float = 5.0) -> tuple[bool, str]:
        with self.lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                return True, f"{self.name} is not running"
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.time() + timeout
        while time.time() < deadline and proc.poll() is None:
            time.sleep(0.15)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        with self.lock:
            self.logs.append(f"[{time.strftime('%H:%M:%S')}] Stopped by user")
        return True, "stopped"

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            running = self.proc is not None and self.proc.poll() is None
            pid = self.proc.pid if running and self.proc else None
            uptime = round(time.time() - self.started_at, 1) if running and self.started_at else 0.0
            return {
                "running": running,
                "pid": pid,
                "uptime_sec": uptime,
                "last_exit_code": self.last_exit_code,
                "logs": list(self.logs),
            }


class StudioState:
    def __init__(self) -> None:
        self.indextts_proc = ManagedProcess("indextts")
        self.job_proc = ManagedProcess("pipeline_job", max_lines=400)
        self.job_meta: dict[str, Any] = {}
        self.ffmpeg_bin = "ffmpeg"
        self.libass_bin: str | None = None
        self.ffprobe_bin = "ffprobe"
        try:
            self.ffmpeg_bin, self.libass_bin, self.ffprobe_bin = detect_ffmpeg_tools()
        except Exception:
            pass

    def check_indextts_health(self, url: str = DEFAULT_TTS_URL) -> dict[str, Any]:
        repo = Path(DEFAULT_INDEXTTS_DIR)
        model = Path(DEFAULT_INDEXTTS_MODEL)
        snap = self.indextts_proc.snapshot()
        http_ok = False
        detail = ""
        try:
            req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    http_ok = True
                    detail = resp.read().decode("utf-8", errors="replace")[:240]
        except Exception as exc:
            detail = str(exc)
        return {
            "url": url,
            "http_ok": http_ok,
            "detail": detail,
            "managed_running": snap["running"],
            "pid": snap["pid"],
            "uptime_sec": snap["uptime_sec"],
            "repo_exists": repo.is_dir(),
            "model_exists": model.exists(),
            "repo_dir": str(repo),
            "model_dir": str(model),
        }

    def check_lm_studio(self, url: str = DEFAULT_LM_URL) -> dict[str, Any]:
        base = normalize_lm_base_url(url)
        try:
            req = urllib.request.Request(f"{base}/models", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("id", "") for m in (data.get("data") or [])]
                return {"ok": True, "url": base, "models": models}
        except Exception as exc:
            return {"ok": False, "url": base, "models": [], "error": str(exc)}

    def load_voices(self) -> dict[str, Any]:
        if VOICE_REGISTRY.is_file():
            try:
                return json.loads(VOICE_REGISTRY.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"default_voice_id": "temp_source", "voices": {}}


STATE = StudioState()


def list_artifacts(out_dir: Path) -> list[dict[str, Any]]:
    if not out_dir.is_dir():
        return []
    wanted = {
        ".mkv",
        ".mp4",
        ".wav",
        ".srt",
        ".ass",
        ".json",
        ".md",
    }
    items = []
    for p in sorted(out_dir.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
        if p.is_file() and p.suffix.lower() in wanted:
            st = p.stat()
            ext = p.suffix.lower()
            kind = "video" if ext in {".mp4", ".mkv"} else "audio" if ext == ".wav" else "doc"
            items.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "kind": kind,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "size_kb": round(st.st_size / 1024, 1),
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                }
            )
    return items[:25]


def osascript_pick(kind: str) -> str:
    if sys.platform != "darwin":
        return ""
    if kind == "dir":
        script = 'POSIX path of (choose folder with prompt "Select Output Directory")'
    else:
        script = 'POSIX path of (choose file with prompt "Select Video or Audio File")'
    proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/status":
            lm_url = (qs.get("lm_url") or [DEFAULT_LM_URL])[0]
            tts_url = (qs.get("tts_url") or [DEFAULT_TTS_URL])[0]
            self._send_json(
                200,
                {
                    "defaults": {
                        "video": DEFAULT_VIDEO,
                        "output_dir": DEFAULT_OUTPUT_DIR,
                        "lm_url": DEFAULT_LM_URL,
                        "lm_model": DEFAULT_LM_MODEL,
                        "tts_url": DEFAULT_TTS_URL,
                    },
                    "indextts": STATE.check_indextts_health(tts_url),
                    "lm_studio": STATE.check_lm_studio(lm_url),
                    "ffmpeg": {
                        "bin": STATE.ffmpeg_bin,
                        "libass_bin": STATE.libass_bin,
                        "has_libass": bool(STATE.libass_bin),
                    },
                    "memory": get_macos_memory_headroom_gb(),
                    "voices": STATE.load_voices(),
                },
            )
            return

        if path == "/api/indextts/logs":
            snap = STATE.indextts_proc.snapshot()
            self._send_json(200, snap)
            return

        if path == "/api/jobs/status":
            snap = STATE.job_proc.snapshot()
            out_dir = Path(STATE.job_meta.get("output_dir") or DEFAULT_OUTPUT_DIR)
            dub_status: dict[str, Any] = {}
            sf = out_dir / "dub_status.json"
            if sf.is_file():
                try:
                    dub_status = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    pass
            self._send_json(
                200,
                {
                    **snap,
                    "meta": STATE.job_meta,
                    "dub_status": dub_status,
                    "artifacts": list_artifacts(out_dir),
                },
            )
            return

        if path == "/api/media/file":
            fpath_str = (qs.get("path") or [""])[0]
            fpath = Path(fpath_str).expanduser() if fpath_str else None
            if not fpath or not fpath.is_file():
                self._send_json(404, {"error": "File not found"})
                return
            ext = fpath.suffix.lower()
            allowed_types = {
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".m4a": "audio/mp4",
                ".mp4": "video/mp4",
                ".mkv": "video/x-matroska",
                ".webm": "video/webm",
                ".srt": "text/plain; charset=utf-8",
                ".ass": "text/plain; charset=utf-8",
                ".md": "text/markdown; charset=utf-8",
                ".json": "application/json; charset=utf-8",
            }
            ctype = allowed_types.get(ext, mimetypes.guess_type(str(fpath))[0] or "application/octet-stream")
            file_size = fpath.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                rng = range_hdr[6:].split(",")[0].strip()
                start_s, _, end_s = rng.partition("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else file_size - 1
                end = min(end, file_size - 1)
                start = max(0, min(start, end))
                length = end - start + 1
                with fpath.open("rb") as fh:
                    fh.seek(start)
                    data = fh.read(length)
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(file_size))
                self.end_headers()
                with fpath.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            return
            return

        if path == "/api/media/frame":
            vpath = (qs.get("path") or [""])[0]
            t_sec = float((qs.get("t") or ["5"])[0] or 5.0)
            if not vpath or not Path(vpath).is_file():
                self._send_json(404, {"error": "Video file not found"})
                return
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                jpg_path = Path(tmp.name)
            try:
                cmd = [
                    STATE.ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{max(0.0, t_sec):.2f}",
                    "-i",
                    vpath,
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(jpg_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or not jpg_path.is_file() or jpg_path.stat().st_size == 0:
                    self._send_json(500, {"error": f"Failed to extract frame: {proc.stderr.strip()}"})
                    return
                data = jpg_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            finally:
                jpg_path.unlink(missing_ok=True)
            return

        # Serve static frontend files
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        file_path = (WEB_DIR / rel).resolve()
        if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        ctype, _ = mimetypes.guess_type(str(file_path))
        raw = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/api/indextts/start":
            port = int(body.get("port") or 7860)
            host = str(body.get("host") or "127.0.0.1")
            default_ref = str(body.get("default_voice_ref") or "")
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "indextts_http_server.py"),
                "--host",
                host,
                "--port",
                str(port),
                "--indextts-dir",
                str(body.get("indextts_dir") or DEFAULT_INDEXTTS_DIR),
                "--model-dir",
                str(body.get("model_dir") or DEFAULT_INDEXTTS_MODEL),
            ]
            if default_ref:
                cmd += ["--default-voice-ref", default_ref]
            ok, msg = STATE.indextts_proc.start(cmd, cwd=SCRIPT_DIR)
            self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
            return

        if path == "/api/indextts/stop":
            ok, msg = STATE.indextts_proc.stop()
            self._send_json(200, {"ok": ok, "message": msg})
            return

        if path == "/api/media/probe":
            vpath = str(body.get("path") or "")
            if not vpath or not Path(vpath).is_file():
                self._send_json(404, {"error": "File not found"})
                return
            info = probe_media(STATE.ffprobe_bin, Path(vpath))
            fmt = info.get("format") or {}
            w, h = 1280, 720
            for s in info.get("streams") or []:
                if s.get("codec_type") == "video":
                    w = int(s.get("width") or w)
                    h = int(s.get("height") or h)
                    break
            self._send_json(
                200,
                {
                    "width": w,
                    "height": h,
                    "duration": float(fmt.get("duration") or 0.0),
                    "size_mb": round(int(fmt.get("size") or 0) / (1024 * 1024), 2),
                },
            )
            return

        if path == "/api/pick-file":
            self._send_json(200, {"path": osascript_pick("file")})
            return

        if path == "/api/pick-dir":
            self._send_json(200, {"path": osascript_pick("dir")})
            return

        if path == "/api/open-path":
            target = Path(str(body.get("path") or DEFAULT_OUTPUT_DIR)).expanduser()
            target.mkdir(parents=True, exist_ok=True)
            if sys.platform == "darwin":
                subprocess.run(["open", str(target)], check=False)
            self._send_json(200, {"ok": True, "path": str(target)})
            return

        if path == "/api/style/save":
            out_dir = Path(str(body.get("output_dir") or DEFAULT_OUTPUT_DIR)).expanduser()
            out_dir.mkdir(parents=True, exist_ok=True)
            style_path = out_dir / "subtitle_style.json"
            style_path.write_text(json.dumps(body.get("style") or {}, ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json(200, {"ok": True, "path": str(style_path)})
            return

        if path == "/api/jobs/start":
            video = str(body.get("video") or DEFAULT_VIDEO).strip()
            out_dir = str(body.get("output_dir") or DEFAULT_OUTPUT_DIR).strip()
            target_lang = str(body.get("target_lang") or "ja").strip()
            subtitle_lang = str(body.get("subtitle_lang") or "auto").strip()
            tts_backend = str(body.get("tts_backend") or "indextts_http").strip()
            tts_url = str(body.get("tts_url") or DEFAULT_TTS_URL).strip()
            lm_url = str(body.get("lm_url") or DEFAULT_LM_URL).strip()
            lm_model = str(body.get("lm_model") or DEFAULT_LM_MODEL).strip()
            voice_id = str(body.get("voice_id") or "").strip()
            voice_ref = str(body.get("voice_ref") or "").strip()
            speed_scale = float(body.get("speed_scale") or 1.0)
            clip_seconds = float(body.get("clip_seconds") or 0.0)
            resume = bool(body.get("resume"))
            skip_tts = bool(body.get("skip_tts"))

            Path(out_dir).mkdir(parents=True, exist_ok=True)
            # Save current live-preview style preset alongside outputs
            if isinstance(body.get("style"), dict):
                (Path(out_dir) / "subtitle_style.json").write_text(
                    json.dumps(body["style"], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            mode = str(body.get("mode") or "dub")
            if mode == "pipeline":
                cmd = [
                    sys.executable,
                    str(SCRIPT_DIR / "pipeline.py"),
                    "--input",
                    video,
                    "--output-dir",
                    out_dir,
                    "--lm-url",
                    lm_url,
                    "--lm-model",
                    lm_model,
                ]
                if clip_seconds > 0:
                    cmd += ["--clip-seconds", str(clip_seconds)]
                if resume:
                    cmd += ["--resume"]
            else:
                cmd = [
                    sys.executable,
                    str(SCRIPT_DIR / "dub_from_transcript.py"),
                    "--video",
                    video,
                    "--output-dir",
                    out_dir,
                    "--lm-url",
                    lm_url,
                    "--lm-model",
                    lm_model,
                    "--tts-backend",
                    tts_backend,
                    "--tts-url",
                    tts_url,
                    "--target-lang",
                    target_lang,
                    "--subtitle-lang",
                    subtitle_lang,
                    "--speed-scale",
                    str(speed_scale),
                ]
                if voice_ref:
                    cmd += ["--voice-ref", voice_ref]
                elif voice_id:
                    cmd += ["--voice-id", voice_id]
                if clip_seconds > 0:
                    cmd += ["--clip-seconds", str(clip_seconds)]
                if resume:
                    cmd += ["--resume"]
                if skip_tts:
                    cmd += ["--skip-tts"]

            STATE.job_meta = {
                "mode": mode,
                "video": video,
                "output_dir": out_dir,
                "target_lang": target_lang,
                "tts_backend": tts_backend,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            ok, msg = STATE.job_proc.start(cmd, cwd=SCRIPT_DIR)
            self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
            return

        if path == "/api/voices/save":
            raw_id = str(body.get("voice_id") or "").strip().lower()
            vid = re.sub(r"[^a-z0-9_-]", "_", raw_id).strip("_")
            if not vid:
                self._send_json(400, {"error": "请填写合法的声线 ID（英文/数字/下划线，如 my_voice）"})
                return
            label = str(body.get("label") or vid).strip()
            lang = str(body.get("lang") or "zh").strip()
            audio_b64 = str(body.get("audio_base64") or "").strip()
            ext = str(body.get("ext") or "webm").strip().lstrip(".").lower()
            src_path_str = str(body.get("source_path") or "").strip()

            voices_dir = SCRIPT_DIR / "voices"
            voices_dir.mkdir(parents=True, exist_ok=True)
            out_wav = voices_dir / f"{vid}.wav"

            tmp_src: Path | None = None
            try:
                if audio_b64:
                    if "," in audio_b64 and audio_b64.startswith("data:"):
                        audio_b64 = audio_b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(audio_b64)
                    with tempfile.NamedTemporaryFile(suffix="." + (ext or "webm"), delete=False) as tf:
                        tf.write(raw_bytes)
                        tmp_src = Path(tf.name)
                    in_file = tmp_src
                elif src_path_str and Path(src_path_str).expanduser().is_file():
                    in_file = Path(src_path_str).expanduser()
                else:
                    self._send_json(400, {"error": "未收到录音数据或有效的本地音频路径"})
                    return

                cmd = [
                    STATE.ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(in_file),
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-af",
                    "highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size < 1000:
                    self._send_json(500, {"error": f"音频转码失败: {proc.stderr.strip()}"})
                    return

                reg = STATE.load_voices()
                reg.setdefault("voices", {})[vid] = {
                    "label": label,
                    "ref_wav": str(out_wav),
                    "lang": lang,
                    "default_speed": 1.0,
                    "notes": "Saved via VideoDub Studio at " + time.strftime("%Y-%m-%d %H:%M"),
                }
                VOICE_REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send_json(200, {"ok": True, "voice_id": vid, "ref_wav": str(out_wav), "voices": reg})
            finally:
                if tmp_src:
                    tmp_src.unlink(missing_ok=True)
            return

        if path == "/api/voices/delete":
            vid = str(body.get("voice_id") or "").strip()
            if not vid or vid == "temp_source":
                self._send_json(400, {"error": "默认临时声线 temp_source 不允许删除"})
                return
            reg = STATE.load_voices()
            entry = (reg.get("voices") or {}).pop(vid, None)
            if entry:
                ref_p = Path(str(entry.get("ref_wav") or ""))
                if ref_p.parent == (SCRIPT_DIR / "voices") and ref_p.is_file():
                    ref_p.unlink(missing_ok=True)
            VOICE_REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
            self._send_json(200, {"ok": True, "voices": reg})
            return

        if path == "/api/jobs/stop":
            ok, msg = STATE.job_proc.stop()
            self._send_json(200, {"ok": ok, "message": msg})
            return

        self._send_json(404, {"error": f"Unknown API: {path}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="VideoDub Studio local Web UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"[VideoDub Studio] serving http://{args.host}:{args.port} (web={WEB_DIR})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[VideoDub Studio] shutting down...", flush=True)
    finally:
        STATE.indextts_proc.stop()
        STATE.job_proc.stop()


if __name__ == "__main__":
    main()
