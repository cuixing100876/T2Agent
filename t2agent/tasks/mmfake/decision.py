
import logging
import math


def _score_from_value(value, default=0):
    """从 value 元组中提取置信度分数并归一化到 [0, 1]。

    参数:
        value: tuple，通常格式为 (is_subtask_terminal, value, reward)。
        default: 提取失败时的回退值。

    返回:
        float: 归一化后的分数。
    """
    try:
        score = value[2]
    except (TypeError, IndexError):
        return default
    if score is None or score == -1:
        return default
    return max(0, min(1, float(score)))


def _set_max(scores, key, score):
    """取 scores[key] 与 score 的较大值写入字典。"""
    scores[key] = max(scores.get(key, -1), score)


def extract_max_reward_item(data_dict):
    """综合三个子任务（text / image / match）的搜索结果，输出最终判定。

    逻辑：
      1. 对每个子任务的终止节点，取 reward 最高的结果；
      2. SUPPORT / MATCH 类结果反向折算为 refute / mismatch 的置信度
         （即 "图片可信" → "图片伪造" 的置信度 = 1 - score）；
      3. 若三个子任务均完成，用几何平均计算 ``finish[original]`` 的
         综合置信度，并乘以 ``sqrt(已完成数/3)`` 作为证据量权重；
      4. 在四个候选标签（text refute / image refute / mismatch /
         original）中取最高分返回。

    参数:
        data_dict: dict，键为动作字符串（如 "Finish[TEXT SUPPORT]"），
                   值为 (is_subtask_terminal, value, reward) 元组。

    返回:
        str: 最终动作标签，如 "finish[text refute]" 或 "finish[original]"。
    """
    scores = {
        "finish[text refute]": -1,
        "finish[image refute]": -1,
        "finish[mismatch]": -1,
        "finish[original]": -1
    }

    original_score=[]

    for key, value in data_dict.items():
        if key == "Finish[MATCH]":
            score = _score_from_value(value, default=1)
            original_score.append(score)
            _set_max(scores, "finish[mismatch]", 1 - score)

        if key == "Finish[MISMATCH]":
            score = _score_from_value(value, default=0)
            original_score.append(1 - score)
            _set_max(scores, "finish[mismatch]", score)

        if key == "Finish[IMAGE SUPPORT]":
            score = _score_from_value(value, default=1)
            original_score.append(score)
            _set_max(scores, "finish[image refute]", 1 - score)

        if key == "Finish[IMAGE REFUTE]":
            score = _score_from_value(value, default=0)
            original_score.append(1 - score)
            _set_max(scores, "finish[image refute]", score)

        if key == "Finish[TEXT SUPPORT]":
            score = _score_from_value(value, default=1)
            original_score.append(score)
            _set_max(scores, "finish[text refute]", 1 - score)

        if key == "Finish[TEXT REFUTE]":
            score = _score_from_value(value, default=0)
            original_score.append(1 - score)
            _set_max(scores, "finish[text refute]", score)

    if original_score:
        out_score = 1
        for s in original_score:
            out_score = out_score * (s** (1 / len(original_score)))
        evidence_weight = math.sqrt(len(original_score)) / math.sqrt(3)
        scores["finish[original]"] = out_score * evidence_weight

    if all(score <= 0 for score in scores.values()):
        logging.warning("incomplete_verification scores=%s", scores)
        return "finish[original]"

    highest_category = max(scores, key=scores.get)
    highest_score = scores[highest_category]

    if highest_score <= 0:
        logging.warning("no_positive_verification_score scores=%s", scores)
        return "finish[original]"

    logging.info("final_decision_scores=%s", scores)
    return highest_category.lower()
