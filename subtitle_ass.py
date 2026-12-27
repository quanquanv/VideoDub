"""Convert bilingual SRT/JSON subtitles to cinematic compact ASS with unified rounded pill.

Design goals (aligned for 1280x720 and arbitrary resolutions):
- Single unified rounded-corner translucent dark backdrop card (Layer 0 vector drawing)
  wrapping both Chinese and English as one cohesive unit — zero per-line box overlap
- Larger, centered Chinese (top, pure white, 38px @ 720p) paired with balanced smaller
  English (bottom, 22px @ 720p)
- Bottom-anchored closer to the bottom edge (MarginV ~22px @ 720p)
- Clause-aware splitting that avoids mid-word Chinese cuts and balances ZH/EN widths
- Karaoke modes:
  - `phrase` (default): smooth weighted \\kf sweep across the English line
  - `word`: exact word-level \\kf timings when word timestamps exist (auto-fallback to phrase)
  - `none`: clean static bilingual subtitles
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)

# ASS colors are &HAABBGGRR (AA=00 opaque, FF=transparent).
COLOR_ZH_WHITE = "&H00FFFFFF&"
COLOR_EN_BASE = "&H00DCDCDC&"       # upcoming / muted off-white
COLOR_EN_HIGHLIGHT = "&H0070D2FF&"  # #FFD270 warm soft gold
COLOR_PILL_BGR = "&H101010&"        # dark charcoal backdrop fill
COLOR_PILL_ALPHA = "&H4E&"          # ~70% opacity (crisp over bright white slides)
COLOR_OUTLINE_DARK = "&H00181818"

ZH_SPLIT_PUNCT = set("，。；：？！、—")
EN_SPLIT_BREAK_RE = re.compile(
    r"(?<=[,;:.!?])\s+|\s+(?=(?:and|or|but|so|because|that|which|how|when|where|while|with|without|if|then)\b)",
    re.IGNORECASE,
)


def _srt_ts_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _hex_to_ass_bgr(hex_color: str, fallback: str = "FFFFFF") -> str:
    clean = str(hex_color or "").strip().lstrip("#")
    if len(clean) == 6:
        try:
            int(clean, 16)
            r, g, b = clean[0:2], clean[2:4], clean[4:6]
            return f"{b}{g}{r}".upper()
        except ValueError:
            pass
    return fallback


def _opacity_to_ass_alpha(opacity: float) -> str:
    # ASS alpha: 00 = fully opaque, FF = fully transparent.
    clamped = max(0.0, min(1.0, float(opacity)))
    alpha = int(round((1.0 - clamped) * 255))
    return f"{alpha:02X}"


def seconds_to_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def seconds_to_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").strip()


def visual_zh_len(text: str) -> float:
    """Estimate visual width in CJK-character units."""
    total = 0.0
    for ch in text:
        code = ord(ch)
        if code > 0x2E7F:
            total += 1.0
        elif ch.isspace():
            total += 0.3
        else:
            total += 0.55
    return total


def estimate_text_px_width(text: str, font_size: int, spacing: float = 0.0) -> float:
    """Conservative pixel-width estimate for PingFang SC rendering in libass."""
    width = 0.0
    for ch in text:
        code = ord(ch)
        if code > 0x2E7F:
            # Full-width CJK glyphs and full-width punctuation
            if ch in "，。；：？！、（）【】《》“”‘’":
                width += font_size * 0.85
            else:
                width += font_size * 1.06
        elif ch.isspace():
            width += font_size * 0.28
        elif ch in "ilIjtf.,;:'!|":
            width += font_size * 0.28
        elif ch in "mwMW":
            width += font_size * 0.78
        elif ch.isupper():
            width += font_size * 0.62
        else:
            width += font_size * 0.50
    if len(text) > 1 and spacing > 0:
        width += (len(text) - 1) * spacing
    return width


def _split_zh_clauses(text: str) -> list[str]:
    """Split Chinese sentence at natural punctuation boundaries, merging tiny heads."""
    text = text.strip()
    if not text:
        return []
    parts: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in ZH_SPLIT_PUNCT:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)

    # Merge tiny leading/middle fragments like "今天，" with the following clause
    merged: list[str] = []
    i = 0
    while i < len(parts):
        cur = parts[i]
        if visual_zh_len(cur) < 6.0 and i + 1 < len(parts):
            merged.append(cur + parts[i + 1])
            i += 2
        elif visual_zh_len(cur) < 4.5 and merged:
            merged[-1] = merged[-1] + cur
            i += 1
        else:
            merged.append(cur)
            i += 1
    return merged or [text]


def _group_parts_into_n(parts: list[str], n: int, sep: str = "") -> list[str]:
    """Merge ordered text parts into `n` balanced contiguous groups."""
    if n <= 1 or len(parts) <= 1:
        return [sep.join(parts).strip()]
    if len(parts) <= n:
        return [p.strip() for p in parts if p.strip()]

    weights = [max(1, len(p)) for p in parts]
    total = sum(weights)
    target = total / n

    groups: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for idx, (part, w) in enumerate(zip(parts, weights)):
        remaining_parts = len(parts) - idx
        remaining_groups = n - len(groups)
        if cur and (cur_w + w * 0.5 > target or remaining_parts < remaining_groups):
            groups.append(sep.join(cur).strip())
            cur = [part]
            cur_w = w
        else:
            cur.append(part)
            cur_w += w
    if cur:
        groups.append(sep.join(cur).strip())

    while len(groups) > n:
        last = groups.pop()
        groups[-1] = (groups[-1] + sep + last).strip()
    return groups


def _split_zh_by_ratios(text: str, ratios: list[float]) -> list[str]:
    """Split Chinese cleanly at clause boundaries (or balanced punctuation) without mid-word breaks."""
    n = len(ratios)
    if n <= 1 or not text.strip():
        return [text.strip()] if text.strip() else []
    clauses = _split_zh_clauses(text)
    if len(clauses) >= n:
        return _group_parts_into_n(clauses, n, sep="")
    return clauses


def _split_en_to_n(text: str, n: int) -> list[str]:
    text = text.strip()
    if n <= 1 or not text:
        return [text] if text else []

    clauses = [c.strip() for c in EN_SPLIT_BREAK_RE.split(text) if c.strip()]
    if len(clauses) >= n:
        return _group_parts_into_n(clauses, n, sep=" ")

    words = text.split()
    if len(words) < n:
        return [text]
    return _group_parts_into_n(words, n, sep=" ")


def split_bilingual_items(
    items: list[dict[str, Any]],
    max_zh_units: float = 24.0,
    max_en_chars: int = 70,
    max_duration: float = 5.5,
) -> list[dict[str, Any]]:
    """Split long bilingual cues at semantic clauses so ZH and EN stay balanced & 1-line."""
    out: list[dict[str, Any]] = []
    next_id = 1

    for item in items:
        start = float(item["start"])
        end = float(item["end"])
        zh = str(item.get("zh") or "").strip()
        en = str(item.get("en") or "").strip()
        words = item.get("words") if isinstance(item.get("words"), list) else None
        dur = max(0.2, end - start)

        zh_len = visual_zh_len(zh)
        en_len = len(en)

        n_zh = int(-(-zh_len // max_zh_units)) if zh_len > max_zh_units else 1
        n_en = int(-(-en_len // max_en_chars)) if en_len > max_en_chars else 1
        n_dur = (
            int(-(-dur // max_duration))
            if (dur > max_duration and (zh_len > 14 or en_len > 45))
            else 1
        )
        n = max(1, n_zh, n_en, n_dur)

        # Prefer splitting only as finely as natural Chinese clauses support (no mid-word cuts)
        zh_clauses = _split_zh_clauses(zh)
        if zh_clauses:
            n = min(n, max(1, len(zh_clauses)))

        while n > 1 and (dur / n) < 1.8:
            n -= 1

        if n == 1:
            out.append(
                {
                    "id": next_id,
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "zh": zh,
                    "en": en,
                    "words": words,
                }
            )
            next_id += 1
            continue

        zh_parts = _group_parts_into_n(zh_clauses, n, sep="")
        actual_n = len(zh_parts)
        en_parts = _split_en_to_n(en, actual_n)

        # Ensure exact 1:1 count
        if len(en_parts) != actual_n:
            actual_n = min(len(zh_parts), len(en_parts))
            zh_parts = _group_parts_into_n(zh_parts, actual_n, sep="")
            en_parts = _group_parts_into_n(en_parts, actual_n, sep=" ")

        weights = [
            max(1.0, len(en_parts[i]) * 0.55 + visual_zh_len(zh_parts[i]) * 1.5)
            for i in range(actual_n)
        ]
        total_w = sum(weights)

        cursor = start
        for i in range(actual_n):
            seg_end = end if i == actual_n - 1 else cursor + dur * (weights[i] / total_w)
            seg_words = None
            if words:
                seg_words = [
                    w
                    for w in words
                    if cursor - 0.05 <= float(w.get("start", cursor)) < seg_end + 0.05
                ]
            out.append(
                {
                    "id": next_id,
                    "start": round(cursor, 3),
                    "end": round(seg_end, 3),
                    "zh": zh_parts[i].strip(),
                    "en": en_parts[i].strip(),
                    "words": seg_words or None,
                }
            )
            next_id += 1
            cursor = seg_end

    return out


def parse_srt_items(srt_text: str) -> list[dict[str, Any]]:
    """Parse bilingual SRT text into structured item dicts."""
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    items: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        time_idx = 1 if len(lines) >= 2 and SRT_TIME_RE.search(lines[1]) else 0
        match = SRT_TIME_RE.search(lines[time_idx])
        if not match:
            continue
        g = match.groups()
        start = _srt_ts_to_seconds(*g[:4])
        end = _srt_ts_to_seconds(*g[4:])
        text_lines = lines[time_idx + 1 :]
        if not text_lines:
            continue
        zh_line = text_lines[0]
        en_line = " ".join(text_lines[1:]) if len(text_lines) > 1 else ""
        items.append({"id": idx, "start": start, "end": end, "zh": zh_line, "en": en_line})
    return items


def write_bilingual_srt(items: list[dict[str, Any]], srt_path: str | Path) -> Path:
    """Write compact bilingual items to UTF-8 SRT."""
    blocks: list[str] = []
    for idx, item in enumerate(items, start=1):
        zh = str(item.get("zh") or "").strip()
        en = str(item.get("en") or "").strip()
        text = f"{zh}\n{en}" if en else zh
        blocks.append(
            f"{idx}\n"
            f"{seconds_to_srt_time(float(item['start']))} --> {seconds_to_srt_time(float(item['end']))}\n"
            f"{text}\n"
        )
    out = Path(srt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(blocks), encoding="utf-8")
    return out


def _rounded_rect_ass_path(w: float, h: float, r: float) -> str:
    """Return ASS vector drawing (`\\p1`) for a rounded rectangle in positive coords (0..w, 0..h).

    Note: libass computes bounding-box origin from non-negative coordinates when anchoring
    with `\\an5\\pos(cx, cy)`, so always emit `(0, 0) .. (w, h)`.
    """
    r = max(2.0, min(r, w / 2.0, h / 2.0))
    k = r * 0.5523  # cubic bezier circle approximation
    x0, y0 = 0.0, 0.0
    x1, y1 = w, h
    pts = [
        f"m {x0 + r:.1f} {y0:.1f}",
        f"l {x1 - r:.1f} {y0:.1f}",
        f"b {x1 - r + k:.1f} {y0:.1f} {x1:.1f} {y0 + r - k:.1f} {x1:.1f} {y0 + r:.1f}",
        f"l {x1:.1f} {y1 - r:.1f}",
        f"b {x1:.1f} {y1 - r + k:.1f} {x1 - r + k:.1f} {y1:.1f} {x1 - r:.1f} {y1:.1f}",
        f"l {x0 + r:.1f} {y1:.1f}",
        f"b {x0 + r - k:.1f} {y1:.1f} {x0:.1f} {y1 - r + k:.1f} {x0:.1f} {y1 - r:.1f}",
        f"l {x0:.1f} {y0 + r:.1f}",
        f"b {x0:.1f} {y0 + r - k:.1f} {x0 + r - k:.1f} {y0:.1f} {x0 + r:.1f} {y0:.1f}",
    ]
    return " ".join(pts)


def _build_karaoke_en_text(
    en_text: str,
    start: float,
    end: float,
    en_size: int,
    karaoke_mode: str,
    words: list[dict[str, Any]] | None = None,
) -> str:
    """Build styled English line with optional ASS \\kf karaoke sweep."""
    en_clean = en_text.strip()
    if not en_clean:
        return ""

    if karaoke_mode == "none":
        return f"{{\\fs{en_size}\\fsp0\\1c{COLOR_EN_BASE}\\b0}}{_escape_ass_text(en_clean)}"

    if karaoke_mode == "word" and words:
        parts: list[str] = [
            f"{{\\fs{en_size}\\fsp0\\1c{COLOR_EN_HIGHLIGHT}\\2c{COLOR_EN_BASE}\\b0}}"
        ]
        cursor = start
        for w in words:
            w_text = _escape_ass_text(str(w.get("word") or w.get("text") or "").strip())
            if not w_text:
                continue
            ws = max(cursor, float(w.get("start", cursor)))
            we = max(ws + 0.04, float(w.get("end", ws + 0.15)))
            gap_cs = int(round(max(0.0, ws - cursor) * 100))
            if gap_cs > 0:
                parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(4, int(round((we - ws) * 100)))
            parts.append(f"{{\\kf{dur_cs}}}{w_text} ")
            cursor = we
        return "".join(parts).rstrip()

    # Default `phrase` mode: smooth character-weighted \\kf sweep across the English phrase.
    tokens = en_clean.split()
    total_cs = max(20, int(round((end - start) * 100)))
    weights = [
        max(
            2.0,
            len(re.sub(r"[^A-Za-z0-9]", "", tok)) + (1.5 if tok[-1:] in ",;:.!?" else 0.5),
        )
        for tok in tokens
    ]
    sum_w = sum(weights) or 1.0

    parts = [f"{{\\fs{en_size}\\fsp0\\1c{COLOR_EN_HIGHLIGHT}\\2c{COLOR_EN_BASE}\\b0}}"]
    allocated = 0
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        if idx == len(tokens) - 1:
            cs = max(4, total_cs - allocated)
        else:
            cs = max(4, int(round(total_cs * (w / sum_w))))
            allocated += cs
        parts.append(f"{{\\kf{cs}}}{_escape_ass_text(tok)} ")
    return "".join(parts).rstrip()


def build_ass_header(
    width: int = 1280,
    height: int = 720,
    font_name: str = "PingFang SC",
    box_style: str = "box",
    style: dict[str, Any] | None = None,
) -> str:
    """Build cinematic ASS header with separate Pill (Layer 0) and Text (Layer 1) styles."""
    cfg = style or {}
    font_name = str(cfg.get("font_name") or font_name)
    raw_box = str(cfg.get("box_style") or box_style)
    box_style = "outline" if raw_box == "outline" else "box"
    scale = max(0.6, height / 720.0)
    zh_size = max(20, int(round(float(cfg.get("zh_size_720p", 38)) * scale)))
    zh_spacing = round(float(cfg.get("zh_spacing", 0.6)) * scale, 2)
    margin_h = max(48, int(round(width * 0.06)))
    margin_v = max(10, int(round(float(cfg.get("margin_v_720p", height * 0.032 / scale)) * scale)))
    zh_bgr = _hex_to_ass_bgr(str(cfg.get("zh_color", "#FFFFFF")), "FFFFFF")
    pill_bgr = _hex_to_ass_bgr(str(cfg.get("pill_color", "#101010")), "101010")
    pill_alpha = _opacity_to_ass_alpha(float(cfg.get("pill_opacity", 0.70)))

    if box_style == "outline":
        outline = max(1.0, round(1.3 * scale, 1))
        shadow = max(1.0, round(1.4 * scale, 1))
        outline_colour = COLOR_OUTLINE_DARK
        back_colour = "&H90000000"
    else:
        # Text itself has no outline/box; Layer 0 draws one shared rounded card behind both lines.
        outline = 0.0
        shadow = 0.0
        outline_colour = "&HFF000000"
        back_colour = "&HFF000000"

    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Pill,{font_name},20,&H{pill_alpha}{pill_bgr},"
        "&HFF000000,&HFF000000,&HFF000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n"
        f"Style: Bilingual,{font_name},{zh_size},&H00{zh_bgr}&,{COLOR_EN_BASE},"
        f"{outline_colour},{back_colour},0,0,0,0,100,100,{zh_spacing},0,1,{outline},{shadow},"
        f"2,{margin_h},{margin_h},{margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def write_bilingual_ass(
    items: list[dict[str, Any]],
    ass_path: str | Path,
    width: int = 1280,
    height: int = 720,
    font_name: str = "PingFang SC",
    karaoke_mode: str = "phrase",
    box_style: str = "box",
    style: dict[str, Any] | None = None,
) -> Path:
    """Write unified rounded-pill bilingual ASS file from structured items."""
    cfg = style or {}
    font_name = str(cfg.get("font_name") or font_name)
    raw_box = str(cfg.get("box_style") or box_style)
    box_style = "outline" if raw_box == "outline" else "box"
    scale = max(0.6, height / 720.0)
    zh_size = max(20, int(round(float(cfg.get("zh_size_720p", 38)) * scale)))
    en_size = max(13, int(round(float(cfg.get("en_size_720p", 22)) * scale)))
    zh_spacing = round(float(cfg.get("zh_spacing", 0.6)) * scale, 2)
    bottom_margin = max(10, int(round(float(cfg.get("margin_v_720p", height * 0.032 / scale)) * scale)))
    pad_x = round(float(cfg.get("pill_pad_x_720p", 26)) * scale, 1)
    pad_y = round(float(cfg.get("pill_pad_y_720p", 10)) * scale, 1)
    corner_r = round(float(cfg.get("pill_radius_720p", 12)) * scale, 1)
    line_gap = round(4 * scale, 1)
    max_pill_w = width * 0.88
    zh_bgr = _hex_to_ass_bgr(str(cfg.get("zh_color", "#FFFFFF")), "FFFFFF")
    en_hl_bgr = _hex_to_ass_bgr(str(cfg.get("en_highlight_color", "#FFD270")), "70D2FF")
    pill_bgr = _hex_to_ass_bgr(str(cfg.get("pill_color", "#101010")), "101010")
    pill_alpha = _opacity_to_ass_alpha(float(cfg.get("pill_opacity", 0.70)))
    zh_color_ass = f"&H00{zh_bgr}&"
    en_hl_ass = f"&H00{en_hl_bgr}&"
    pill_bgr_ass = f"&H{pill_bgr}&"
    pill_alpha_ass = f"&H{pill_alpha}&"

    lines = [
        build_ass_header(
            width=width,
            height=height,
            font_name=font_name,
            box_style=box_style,
            style=cfg,
        )
    ]

    cx = width / 2.0
    for item in items:
        start = float(item["start"])
        end = float(item["end"])
        zh_raw = str(item.get("zh") or "").strip()
        en_raw = str(item.get("en") or "").strip()
        words = item.get("words") if isinstance(item.get("words"), list) else None

        # Auto-fit guard: shrink font slightly for extra-long single cues so text NEVER overflows pill
        avail_w = max(200.0, max_pill_w - pad_x * 2)
        zh_w = estimate_text_px_width(zh_raw, zh_size, spacing=zh_spacing) if zh_raw else 0.0
        en_w = estimate_text_px_width(en_raw, en_size, spacing=0.0) if en_raw else 0.0
        eff_zh_size = zh_size
        if zh_raw and zh_w > avail_w:
            eff_zh_size = max(18, int(zh_size * (avail_w / zh_w) * 0.96))
            zh_w = estimate_text_px_width(zh_raw, eff_zh_size, spacing=zh_spacing)
        eff_en_size = en_size
        if en_raw and en_w > avail_w:
            eff_en_size = max(12, int(en_size * (avail_w / en_w) * 0.96))
            en_w = estimate_text_px_width(en_raw, eff_en_size, spacing=0.0)

        zh = _escape_ass_text(zh_raw)
        zh_fs_tag = f"\\fs{eff_zh_size}" if eff_zh_size != zh_size else ""
        zh_part = f"{{\\1c{zh_color_ass}{zh_fs_tag}\\fsp{zh_spacing}\\b0}}{zh}" if zh else ""
        en_part = _build_karaoke_en_text(
            en_raw,
            start=start,
            end=end,
            en_size=eff_en_size,
            karaoke_mode=karaoke_mode,
            words=words,
        ).replace(COLOR_EN_HIGHLIGHT, en_hl_ass)

        if zh_part and en_part:
            text = f"{zh_part}\\N{en_part}"
        else:
            text = zh_part or en_part
        if not text:
            continue

        t_start = seconds_to_ass_time(start)
        t_end = seconds_to_ass_time(end)

        # Layer 0: single cohesive rounded-corner dark backdrop pill centered behind both lines
        if box_style != "outline":
            content_w = max(zh_w, en_w)
            pill_w = min(max_pill_w, content_w + pad_x * 2)
            # Estimate total visual height of ZH line + gap + EN line
            if zh_raw and en_raw:
                content_h = eff_zh_size * 1.08 + eff_en_size * 1.08 + line_gap
            elif zh_raw:
                content_h = eff_zh_size * 1.12
            else:
                content_h = eff_en_size * 1.12
            pill_h = content_h + pad_y * 2
            # Center Y of pill sits directly behind the bottom-aligned text block
            pill_cy = height - bottom_margin - content_h / 2.0
            rect_path = _rounded_rect_ass_path(pill_w, pill_h, corner_r)
            lines.append(
                f"Dialogue: 0,{t_start},{t_end},Pill,,0,0,0,,"
                f"{{\\an5\\pos({cx:.1f},{pill_cy:.1f})\\1c{pill_bgr_ass}\\1a{pill_alpha_ass}"
                f"\\bord0\\shad0\\p1}}{rect_path}{{\\p0}}\n"
            )

        # Layer 1: centered text block (explicitly centered vertically inside pill bottom margin)
        lines.append(
            f"Dialogue: 1,{t_start},{t_end},Bilingual,,0,0,0,,"
            f"{{\\an2\\pos({cx:.1f},{height - bottom_margin:.1f})}}{text}\n"
        )

    out = Path(ass_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines), encoding="utf-8")
    return out


def convert_srt_to_ass(
    srt_path: str | Path,
    ass_path: str | Path,
    width: int = 1280,
    height: int = 720,
    font_name: str = "PingFang SC",
    karaoke_mode: str = "phrase",
    box_style: str = "box",
    split_long: bool = True,
) -> Path:
    """Convert bilingual SRT file to unified rounded-pill styled ASS file."""
    srt_file = Path(srt_path)
    items = parse_srt_items(srt_file.read_text(encoding="utf-8"))
    if split_long:
        items = split_bilingual_items(items)
    return write_bilingual_ass(
        items,
        ass_path,
        width=width,
        height=height,
        font_name=font_name,
        karaoke_mode=karaoke_mode,
        box_style=box_style,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert bilingual SRT/JSON to unified rounded-pill ASS subtitles."
    )
    parser.add_argument("input_file", help="Path to bilingual .srt or .json file")
    parser.add_argument("output_ass", help="Path to output .ass file")
    parser.add_argument("--width", type=int, default=1280, help="Video width (PlayResX)")
    parser.add_argument("--height", type=int, default=720, help="Video height (PlayResY)")
    parser.add_argument("--font", default="PingFang SC", help="Subtitle font family")
    parser.add_argument(
        "--karaoke-mode",
        choices=["phrase", "word", "none"],
        default="phrase",
        help="Karaoke highlight mode (default: phrase)",
    )
    parser.add_argument(
        "--box-style",
        choices=["box", "outline"],
        default="box",
        help="Backdrop style: unified rounded dark card (default) or thin outline",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Disable automatic splitting of long subtitles into compact 1-line phrases",
    )
    args = parser.parse_args()

    inp = Path(args.input_file)
    if inp.suffix.lower() == ".json":
        items = json.loads(inp.read_text(encoding="utf-8"))
    else:
        items = parse_srt_items(inp.read_text(encoding="utf-8"))

    if not args.no_split:
        items = split_bilingual_items(items)

    out = write_bilingual_ass(
        items,
        args.output_ass,
        width=args.width,
        height=args.height,
        font_name=args.font,
        karaoke_mode=args.karaoke_mode,
        box_style=args.box_style,
    )
    print(f"ASS subtitle written to: {out} ({len(items)} cues, mode={args.karaoke_mode})")


if __name__ == "__main__":
    main()
