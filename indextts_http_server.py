#!/usr/bin/env python3
"""Minimal local HTTP wrapper for IndexTTS-2.5 (`solar2ain/mlx-indextts`).

Endpoints:
- GET  /health -> {"status": "ok", "model": ..., "repo": ..., "memory": {...}}
- POST /tts    -> JSON {"text", "voice_ref", "target_lang", "speed_scale", "reading_hint"}
                  returns `audio/wav` bytes.

Zero external dependencies (Python stdlib only). Calls `uv run mlx-indextts generate`
in the configured `--indextts-dir`. If you later want resident in-memory inference,
replace `run_mlx_indextts()` with direct Python calls to `mlx_indextts`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from tts_client import get_macos_memory_headroom_gb


class IndexTTSHandler(BaseHTTPRequestHandler):
    repo_dir: Path
    model_dir: Path
    default_voice_ref: str
    default_lang: str

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            self._send_json(
                200,
                {
                    "status": "ok" if (self.repo_dir.is_dir() and self.model_dir.exists()) else "degraded",
                    "repo_dir": str(self.repo_dir),
                    "repo_exists": self.repo_dir.is_dir(),
                    "model_dir": str(self.model_dir),
                    "model_exists": self.model_dir.exists(),
                    "memory": get_macos_memory_headroom_gb(),
                },
            )
            return
        self._send_json(404, {"error": f"Unknown path: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/tts":
            self._send_json(404, {"error": f"Unknown path: {self.path}"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            req = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        text = str(req.get("text") or "").strip()
        voice_ref = str(req.get("voice_ref") or self.default_voice_ref).strip()
        target_lang = str(req.get("target_lang") or self.default_lang).strip()
        if not text:
            self._send_json(400, {"error": "Missing required field: text"})
            return
        if not voice_ref or not Path(voice_ref).is_file():
            self._send_json(400, {"error": f"voice_ref not found: {voice_ref}"})
            return
        if not self.repo_dir.is_dir() or not self.model_dir.exists():
            self._send_json(
                503,
                {"error": "IndexTTS repo or model not ready", "repo": str(self.repo_dir), "model": str(self.model_dir)},
            )
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            out_wav = Path(tmp.name)
        try:
            speed_scale = float(req.get("speed_scale") or 1.0)
            dur_factor = max(0.6, min(1.6, 1.0 / max(0.5, speed_scale)))
            venv_bin = self.repo_dir / ".venv" / "bin" / "index-tts-2.5-mlx"
            cmd_prefix = [str(venv_bin)] if venv_bin.is_file() else ["index-tts-2.5-mlx"]
            lang = target_lang if target_lang in ("zh", "en", "ja", "yue") else "ja"
            cmd = [
                *cmd_prefix,
                "synth",
                "--model-dir",
                str(self.model_dir),
                "--ref",
                voice_ref,
                "--text",
                text,
                "--lang",
                lang,
                "--duration-factor",
                f"{dur_factor:.3f}",
                "--out",
                str(out_wav),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
            if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
                self._send_json(
                    500,
                    {"error": "mlx-indextts failed", "stderr": proc.stderr.strip()[-500:]},
                )
                return
            wav_bytes = out_wav.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)
        finally:
            out_wav.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal HTTP wrapper for mlx-indextts (IndexTTS-2.5)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--indextts-dir", default=str(Path.home() / "mlx-indextts"))
    parser.add_argument(
        "--model-dir",
        default=str(Path.home() / "mlx-indextts" / "models" / "IndexTTS-2.5-mlx"),
    )
    parser.add_argument("--default-voice-ref", default="")
    parser.add_argument("--default-lang", default="ja")
    args = parser.parse_args()

    IndexTTSHandler.repo_dir = Path(args.indextts_dir).expanduser()
    IndexTTSHandler.model_dir = Path(args.model_dir).expanduser()
    IndexTTSHandler.default_voice_ref = args.default_voice_ref
    IndexTTSHandler.default_lang = args.default_lang

    server = HTTPServer((args.host, args.port), IndexTTSHandler)
    print(
        f"[indextts_http_server] listening on http://{args.host}:{args.port} "
        f"(model={IndexTTSHandler.model_dir}, exists={IndexTTSHandler.model_dir.exists()})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[indextts_http_server] stopped.", flush=True)


if __name__ == "__main__":
    main()
