# Local Video Translation & Lecture Pipeline

面向 macOS（Apple Silicon）的本地串行视频翻译与讲义生成流水线。仅依赖 Python 3 标准库与 `ffmpeg` / `ffprobe`，无需额外 `pip` 依赖。

## 产物说明

默认输出到 `/Users/vedio-en2zh/output/`（可通过 `--output-dir` 覆盖）：

1. `audio.wav` — 16kHz 单声道 PCM 中间音轨
2. `transcript.json` — 带时间轴的英文转写结果
3. `bilingual.srt` — 上下双语 SRT（中文在上、英文在下）
4. `bilingual.json` — 结构化双语字幕数据
5. `bilingual.ass` — 带字号/描边/底边距的 ASS 双语字幕
6. `<name>.bilingual.mkv` — 流拷贝原画质与音轨 + 可开关双语软字幕轨
7. `<name>.hardsub.mp4` — 烧录中英双语 ASS 字幕的 MP4（需 `libass`）
8. `lecture.md` — 带时间轴锚点、核心概念与术语表的 Markdown 讲义

## 依赖安装

Homebrew 默认版 `ffmpeg` 不包含 `libass`（无法使用 `ass` 硬字幕烧录滤镜）。建议安装 `ffmpeg-full`：

```bash
brew install ffmpeg-full
```

脚本会自动优先探测 `/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg`（以及 `/usr/local/opt/ffmpeg-full/bin/ffmpeg`）。
如果当前环境暂未安装 `ffmpeg-full`，流水线会优雅降级：先正常产出 `MKV` 软字幕和 `lecture.md`，并提示安装命令，不会中断流程。安装完 `ffmpeg-full` 后加 `--resume` 即可补跑硬字幕 MP4。

## 服务前提

- 本地 ASR 服务：`http://127.0.0.1:1235`（通过 `local-voice-server` 的 `start.sh` 启动）
- LM Studio 服务：`http://192.168.31.132:1234/v1`，模型 `qwen/qwen3.6-35b-a3b`（可用环境变量 `LM_STUDIO_URL`、`LM_STUDIO_MODEL` 覆盖）

## 冒烟测试（前 30 秒）

```bash
python3 ~/video_pipeline/pipeline.py \
  --input "/Users/vedio-en2zh/US Market Concept Overview.mp4" \
  --clip-seconds 30
```

## 完整运行

```bash
python3 ~/video_pipeline/pipeline.py \
  --input "/Users/vedio-en2zh/US Market Concept Overview.mp4"
```

可选参数：

- `--glossary <path>`：传入 `.json` 或 `.txt` 课程术语表
- `--output-dir <dir>`：覆盖默认输出目录
- `--resume`：跳过已生成且非空的中间产物，断点续跑（例如补跑硬字幕 MP4 或重跑讲义）
- `--asr-url` / `--lm-url` / `--lm-model`：临时覆盖服务地址与模型
- `--ffmpeg-bin <path>`：手动指定带 `libass` 的 `ffmpeg` 路径

## 常见报错排查

### 1. 硬字幕 MP4 被跳过或提示没有 `ass` 滤镜
检查 `ffmpeg-full` 是否安装并包含 `ass` 滤镜：

```bash
/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg -filters | grep " ass "
```

### 2. `ffmpeg` 滤镜路径转义失败
若视频或输出目录包含空格、冒号、方括号或单引号，脚本已在 `escape_ffmpeg_filter_path()` 中自动转义。如手动调试滤镜，请使用单引号包裹并转义 `:`、`\`、`'`、`,`。

### 3. 字幕时间轴漂移
`local-voice-server` 当前仅返回纯文本（无词级时间戳），因此脚本通过 `silencedetect` 切分语音窗口并按窗口起止时间对齐。若某视频背景噪声较大导致窗口切分过碎或过长，可在 `pipeline.py` 中调整 `noise_db`（默认 `-32dB`）或通过 `--max-seg-sec`（默认 `10.0`）调整单段最大时长。

### 4. LM Studio JSON 解析失败
脚本会自动去除 `<think>...</think>` 思考块并提取 JSON 数组，最多重试 3 次；仍失败时保留英文原文避免整条流水线中断。若频繁失败，可尝试减小 `--batch-size`（例如 `--batch-size 5`）。
