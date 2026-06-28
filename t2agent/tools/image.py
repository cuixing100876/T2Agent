"""图像侧工具：加载预计算的 veracity / entity JSON 并解析图片路径。"""

import json
import logging
import os


# veracity 分类的自然语言模板，按 fact / not fact 两种结果选用
_VERACITY_TEMPLATES = {
    "not fact": "the news image goes againts the objective facts.",
    "fact":     "the news image conforms to the objective facts.",
}


def load_image_veracity(file_path):
    """读取预先算好的图像 veracity 分类结果，构建以 image_path 为 key
    的 dict。每个条目解析为一段自然语言解释（模板 + 'Because: ...'
    推理，从分类器的 Observation 字段抽出来）。

    如果顶层 JSON 不是 list（即不是 pipeline 产出的格式）就抛
    ValueError。
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("文件内容不是一个列表")

    result_dict = {}
    for item in data:
        if "image_path" in item and "answer" in item:
            if "not fact" in item["answer"][0].lower():
                mykey = "not fact"
            else:
                mykey = "fact"
            image_path = "/" + item["image_path"].split("//")[-1]
            result_dict[image_path] = (
                _VERACITY_TEMPLATES[mykey]
                + " Because: "
                + item["question"][0].split("Observation:")[1].split("\n")[0].strip()
            )
        else:
            logging.warning("invalid_image_veracity_item=%s", item)
    return result_dict


def load_image_entity(file_path):
    """读取预先算好的 entity 识别结果，原样返回。这里不做任何转换——
    调用方自己用 image_path 作 key 去查 dict。
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)


def resolve_image_path(image_path, data_dict):
    """在 ``data_dict`` 里查 ``image_path``，尝试几种路径变体归一化
    （Windows vs POSIX 分隔符、是否带前导斜杠、basename fallback）。

    如果所有变体都不匹配则抛 KeyError，错误信息里带原始输入路径——
    调用方可以选择 catch 后降级，而不是直接 abort 整个样本。
    """
    candidates = [
        image_path,
        image_path.replace("\\", "/"),
        image_path.replace("\\", "/").strip("./"),
        "/" + image_path.replace("\\", "/").strip("./"),
        "/" + image_path.split("//")[-1],
        image_path.split("//")[-1],
    ]
    for c in candidates:
        if c in data_dict:
            return data_dict[c]
    # basename fallback：所有完整路径都没命中，最后看看 basename 能否匹配
    basename = os.path.basename(image_path.replace("\\", "/"))
    for key in data_dict:
        if os.path.basename(key.replace("\\", "/")) == basename:
            return data_dict[key]
    raise KeyError(f"image path not found: {image_path}")
