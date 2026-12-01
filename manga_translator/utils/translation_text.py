import unicodedata
from typing import Any, Optional

_TRAILING_REMOVABLE_PUNCT_CHARS = ".。．｡︒﹒,，︐﹐‚„"
_TRAILING_CLOSERS = "\"'”’)]}）］】〉》」』"


def _is_ignorable_tail_char(char: str) -> bool:
    """行尾可忽略字符：空白 + 零宽/格式字符（LLM 输出里很常见）。

    这类字符本身不可见，却会挡在句号后面，导致"末尾去句号"失效。
    """
    return char.isspace() or unicodedata.category(char) == "Cf"


def _match_trailing_break_marker(text: str, end: int) -> Optional[int]:
    """若 ``text[:end]`` 紧邻一个换行标记结尾，返回该标记起点（线性扫描，无正则回溯）。"""
    if end <= 0:
        return None
    last = text[end - 1]
    if last == "]":
        return end - 4 if end >= 4 and text[end - 4:end].upper() == "[BR]" else None
    if last == "】":
        return end - 4 if end >= 4 and text[end - 4:end].upper() == "【BR】" else None
    if last == "}":
        return end - 4 if end >= 4 and text[end - 4:end].upper() == "{BR}" else None
    if last == ">":
        pos = end - 1
        if pos > 0 and text[pos - 1] == "/":
            pos -= 1
        while pos > 0 and text[pos - 1].isspace():
            pos -= 1
        if pos >= 3 and text[pos - 3:pos].upper() == "<BR":
            return pos - 3
    return None


def _split_text_tail(text: str) -> tuple[str, str]:
    """把正文与"尾部修饰"分开，尾部修饰包含闭合符号、空白和换行标记。

    闭合符号、空白/零宽字符与换行标记会交替出现（``你好。\u200b”``、
    ``你好。[BR]``），因此这里做一次从尾到头的连续线性扫描，既不遗漏交替尾部，
    也不会在大量尾随空白上触发回溯。
    """
    value = str(text or "")
    end = len(value)

    while end > 0:
        # 先检查换行标记：``[BR]`` 的 ``]`` 也在闭合符号集合里，
        # 若先按单字符剥离就会把标记拆散，永远匹配不到。
        marker_start = _match_trailing_break_marker(value, end)
        if marker_start is not None:
            end = marker_start
            continue
        char = value[end - 1]
        if _is_ignorable_tail_char(char) or char in _TRAILING_CLOSERS:
            end -= 1
            continue
        break

    return value[:end], value[end:]


def has_terminal_punctuation(text: str) -> bool:
    body, _suffix = _split_text_tail(text)
    if not body:
        return False

    last_char = body[-1]
    if last_char in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return True

    return unicodedata.category(last_char).startswith("P")


def _ends_with_ascii_ellipsis(body: str) -> bool:
    """正文是否以三个及以上 ASCII 点结尾（英文省略号）。"""
    count = 0
    for char in reversed(body):
        if char != ".":
            break
        count += 1
    return count >= 3


def _strip_trailing_period_str_with_removed(text: str) -> tuple[str, Optional[str]]:
    value = str(text or "")
    if not value:
        return value, None
    body, suffix = _split_text_tail(value)
    if not body or body[-1] not in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return value, None
    if _ends_with_ascii_ellipsis(body):
        # "Hello..." 是省略号，不该被削成 "Hello.."
        return value, None
    return body[:-1] + suffix, body[-1]


def strip_trailing_period(text: str) -> str:
    """无条件去掉末尾的一个句读（句号或逗号），保留闭合引号与尾随空白。

    只删一个字符：省略号、问号、感叹号不在 ``_TRAILING_REMOVABLE_PUNCT_CHARS``
    里，因此不会被误删；``……`` 之类多字符标点也不会被截断。
    """
    return _strip_trailing_period_str_with_removed(text)[0]


def _iter_leaf_text_runs(blocks) -> list[dict]:
    """按阅读顺序收集富文本块里承载正文的 text run（ruby 只取 base）。"""
    runs: list[dict] = []
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        for inline in block.get("inlines") or []:
            if not isinstance(inline, dict):
                continue
            inline_type = inline.get("type", "text")
            if inline_type == "text":
                runs.append(inline)
            elif inline_type == "ruby":
                runs.extend(
                    run for run in inline.get("base") or [] if isinstance(run, dict)
                )
            elif inline_type == "tcy":
                runs.extend(
                    run for run in inline.get("content") or [] if isinstance(run, dict)
                )
    return runs


def _strip_last_removable_punct_from_blocks(blocks) -> Optional[str]:
    flat: list[tuple[dict, int, str]] = []
    for run in _iter_leaf_text_runs(blocks):
        text = run.get("text")
        if not isinstance(text, str):
            continue
        flat.extend((run, index, char) for index, char in enumerate(text))
    if not flat:
        return None

    end = len(flat)
    while end > 0 and (
        _is_ignorable_tail_char(flat[end - 1][2])
        or flat[end - 1][2] in _TRAILING_CLOSERS
    ):
        # 闭合符号与零宽/空白可能交替出现，必须一起跳，不能分两趟
        end -= 1

    if end <= 0 or flat[end - 1][2] not in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return None

    # 跨 run 统计连续 ASCII 点，避免把 "Hello..." 削成 "Hello.."
    dot_count = 0
    cursor = end - 1
    while cursor >= 0 and flat[cursor][2] == ".":
        dot_count += 1
        cursor -= 1
    if dot_count >= 3:
        return None

    position = end
    run, index, removed_char = flat[position - 1]
    text = run["text"]
    run["text"] = text[:index] + text[index + 1:]
    return removed_char


def _insert_char_before_tail_in_blocks(blocks, char: str) -> bool:
    runs = _iter_leaf_text_runs(blocks)
    flat: list[tuple[dict, int, str]] = []
    for run in runs:
        text = run.get("text")
        if not isinstance(text, str):
            continue
        flat.extend((run, index, ch) for index, ch in enumerate(text))

    if flat:
        end = len(flat)
        while end > 0 and (
            _is_ignorable_tail_char(flat[end - 1][2])
            or flat[end - 1][2] in _TRAILING_CLOSERS
        ):
            end -= 1
        if end > 0:
            run, index, _ch = flat[end - 1]
            text = run["text"]
            run["text"] = text[:index + 1] + char + text[index + 1:]
        else:
            run, index, _ch = flat[0]
            text = run["text"]
            run["text"] = text[:index] + char + text[index:]
        return True

    for run in reversed(runs):
        if isinstance(run.get("text"), str):
            run["text"] = run["text"] + char
            return True

    if isinstance(blocks, list) and blocks:
        last_block = blocks[-1]
        if isinstance(last_block, dict):
            inlines = last_block.setdefault("inlines", [])
            if isinstance(inlines, list):
                inlines.append({"type": "text", "text": char, "style": {}})
                return True
    return False


def strip_trailing_period_with_removed(value: Any) -> tuple[Any, Optional[str]]:
    """纯文本或 richtext.v1 文档统一去掉末尾一个句读，同时返回被移除的字符。"""
    if isinstance(value, str):
        return _strip_trailing_period_str_with_removed(value)

    try:
        from ..rendering.rich_text import ensure_rich_text_document, is_rich_text_document
    except ImportError:  # pragma: no cover - 仅在包结构异常时触发
        return value, None

    if not is_rich_text_document(value):
        return value, None

    document = ensure_rich_text_document(value).to_dict()
    removed_char = _strip_last_removable_punct_from_blocks(document.get("blocks"))
    if removed_char is not None:
        return document, removed_char
    return value, None


def strip_trailing_period_from_value(value: Any) -> Any:
    """纯文本或 richtext.v1 文档统一去掉末尾一个句读。

    返回新值，不修改入参；无法处理的值（None、非 richtext 字典）原样返回。
    """
    return strip_trailing_period_with_removed(value)[0]


def restore_trailing_period_to_value(value: Any, char: str) -> Any:
    """把渲染期临时去掉的末尾句读插回原位（纯文本或 richtext.v1 均返回新值）。"""
    if not char:
        return value
    if isinstance(value, str):
        body, suffix = _split_text_tail(value)
        return body + char + suffix

    try:
        from ..rendering.rich_text import ensure_rich_text_document, is_rich_text_document
    except ImportError:  # pragma: no cover - 仅在包结构异常时触发
        return value

    if not is_rich_text_document(value):
        return value

    document = ensure_rich_text_document(value).to_dict()
    if _insert_char_before_tail_in_blocks(document.get("blocks"), char):
        return document
    return value


def remove_trailing_period_if_needed(source_text: str, translation_text: str, enabled: bool) -> str:
    translation = str(translation_text or "")
    if not enabled or not translation or has_terminal_punctuation(source_text):
        return translation

    body, suffix = _split_text_tail(translation)
    if not body or body[-1] not in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return translation

    if len(body) >= 2 and body[-2] in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return translation

    return body[:-1] + suffix
