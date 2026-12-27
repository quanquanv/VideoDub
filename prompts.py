"""Prompt builders for bilingual subtitle translation and lecture note generation."""

from __future__ import annotations

from typing import Any


def format_timestamp_mmss(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS if >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_translation_messages(
    batch: list[dict[str, Any]],
    prev_context: list[dict[str, Any]],
    next_context: list[dict[str, Any]],
    glossary_text: str = "",
) -> list[dict[str, str]]:
    """Build chat messages for sliding-window EN->ZH subtitle translation."""
    system_prompt = (
        "你是一名专业的技术与商业课程字幕翻译工程师。"
        "请将给定的英文字幕批量翻译为简洁、准确、自然的简体中文字幕。\n"
        "严格遵守以下要求：\n"
        "1. 仅输出合法的 JSON 数组，不要输出 Markdown 代码块标记，不要输出任何额外解释。\n"
        "2. 数组中的每一项必须是对象，且仅包含两个字段：\"id\"（整数，与输入严格一致）和 \"zh\"（简体中文译文字符串）。\n"
        "3. 保留代码标识符、数学公式、数字、单位、品牌名、产品名和常见英文专有名词（必要时可保留英文原词或使用中文加括号首次标注）。\n"
        "4. 译文需适合屏幕阅读，语义完整、克制自然，避免过度意译，不要在字幕中加入任何 Emoji。\n"
        "5. 严格按输入顺序返回，不得合并、拆分或遗漏任何一条字幕。"
    )

    glossary_section = ""
    if glossary_text.strip():
        glossary_section = f"\n【课程术语表（翻译时优先遵守）】\n{glossary_text.strip()}\n"

    prev_lines = "\n".join(
        f"[{format_timestamp_mmss(item['start'])}] {item['en']}"
        for item in prev_context
    ) or "(无)"
    next_lines = "\n".join(
        f"[{format_timestamp_mmss(item['start'])}] {item['en']}"
        for item in next_context
    ) or "(无)"

    target_payload = [
        {"id": int(item["id"]), "en": item["en"].strip()}
        for item in batch
    ]

    import json

    user_prompt = (
        f"{glossary_section}"
        f"【上文语境（仅参考，不要翻译输出）】\n{prev_lines}\n\n"
        f"【下文语境（仅参考，不要翻译输出）】\n{next_lines}\n\n"
        "【待翻译字幕（请返回等长 JSON 数组）】\n"
        f"{json.dumps(target_payload, ensure_ascii=False, indent=2)}\n\n"
        "请直接输出 JSON 数组，格式示例：[{\"id\": 1, \"zh\": \"...\"}]"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_lecture_messages(
    video_title: str,
    duration_seconds: float,
    transcript_items: list[dict[str, Any]],
    glossary_text: str = "",
) -> list[dict[str, str]]:
    """Build chat messages for generating a structured Markdown lecture handout."""
    system_prompt = (
        "你是一名严谨的课程讲义整理专家。"
        "请根据提供的英文教学视频字幕（含时间戳与中文译文），生成一份结构清晰、便于检索和复习的简体中文 Markdown 教学讲义。\n"
        "严格遵守以下要求：\n"
        "1. 语言干净克制、专业准确，不要使用任何 Emoji。\n"
        "2. 保留专有名词、数据指标、公式与关键英文术语。\n"
        "3. 所有章节与要点均须标注对应的时间轴锚点（格式：`[MM:SS]`）。\n"
        "4. 只依据字幕实际出现的内容整理，不要编造未提及的事实或数据；若片段较短，如实浓缩即可。"
    )

    glossary_section = ""
    if glossary_text.strip():
        glossary_section = f"\n【参考术语表】\n{glossary_text.strip()}\n"

    transcript_lines = []
    for item in transcript_items:
        ts = format_timestamp_mmss(float(item["start"]))
        en = item.get("en", "").strip()
        zh = item.get("zh", "").strip()
        if zh:
            transcript_lines.append(f"[{ts}] ZH: {zh} | EN: {en}")
        else:
            transcript_lines.append(f"[{ts}] EN: {en}")

    transcript_block = "\n".join(transcript_lines)
    duration_str = format_timestamp_mmss(duration_seconds)

    user_prompt = (
        f"视频标题：{video_title}\n"
        f"视频时长：{duration_str}\n"
        f"{glossary_section}\n"
        "请按以下结构输出 Markdown 讲义：\n"
        f"# {video_title} — 教学讲义\n\n"
        "## 内容概览\n"
        "用 2-4 句话概括核心主题与结论。\n\n"
        "## 时间轴章节\n"
        "按逻辑段落列出小节标题（带 `[MM:SS]` 起始时间）与要点。\n\n"
        "## 核心概念\n"
        "提炼关键概念、论点、数据或方法论，并附上 `[MM:SS]` 出处。\n\n"
        "## 术语表\n"
        "使用 Markdown 表格列出：| 英文术语 | 中文译名 | 简明说明 | 首次出现 |\n\n"
        "以下是带时间轴的双语字幕：\n"
        f"{transcript_block}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
