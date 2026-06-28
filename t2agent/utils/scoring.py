"""纯文本解析工具：从 LLM 输出中提取数值分数。"""

import logging
import re


def value_outputs_unwrap(evaluate_prompt: str) -> int:
    """从 evaluate prompt 的文本回复中提取 1-10 的 correctness score。

    尝试多种常见格式：
      - "correctness score is 8"
      - "score is 7"
      - "8 / 10"
      - 单独的数字
    失败时回退到中性分 5。
    """
    text = str(evaluate_prompt or "")
    patterns = [
        r"correctness score is\s*(10|[1-9])",
        r"score is\s*(10|[1-9])",
        r"\b(10|[1-9])\s*/\s*10\b",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return int(matches[-1])
    matches = re.findall(r"\b(10|[1-9])\b", text)
    if matches:
        return int(matches[-1])
    logging.warning("could_not_parse_value_score")
    return 5
