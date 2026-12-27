# Voice Registry (`~/video_pipeline/voices/`)

用于管理多语种配音的参考音色（`voice_id`）。

## 明天替换成自己的声线步骤
1. 录制一段 **6–10 秒** 干净、无背景音乐、语速平稳的 WAV 音频（建议 24kHz 单声道 PCM，放于 `~/video_pipeline/voices/my_voice.wav`）。
2. 在 `registry.json` 的 `"voices"` 中新增条目：
   ```json
   "my_voice": {
     "label": "My natural voice",
     "ref_wav": "/Users/lizhiwen/video_pipeline/voices/my_voice.wav",
     "lang": "zh",
     "default_speed": 1.0,
     "notes": "Personal reference recording"
   }
   ```
3. 运行 `dub_from_transcript.py` 时传入 `--voice-id my_voice` 即可切换（`--voice-ref` 优先级高于 `--voice-id`）。
