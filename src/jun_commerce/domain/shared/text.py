"""文本规范化和自由文本出站保护。"""

import re

_WIDTH = {n: n - 0xFEE0 for n in range(0xFF01, 0xFF5F)}
_WIDTH.update({0x3000: ord(" "), 0xFFE5: ord("¥"), 0xFFE1: ord("£")})
LONG_NUMBER = re.compile(r"\d{20,}")


def normalize_width(text: str) -> str:
    return text.translate(_WIDTH)


def unwrap_json_fence(content: str) -> str:
    """Accept a single fenced model response without extracting JSON from prose."""
    text = content.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    return match[1] if match else text


def mask_long_numbers(text: str, mask: str) -> str:
    """超过常规卡号长度的连续数字用途不明，对外整段遮盖。"""
    return LONG_NUMBER.sub(mask, text)
