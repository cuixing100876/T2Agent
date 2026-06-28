import os
import json
import logging
import backoff
import openai
completion_tokens = prompt_tokens = 0
openai.api_key = os.getenv("OPENAI_API_KEY", "")
openai.api_base = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

@backoff.on_exception(backoff.expo, openai.error.OpenAIError, max_time=30)
def completions_with_backoff(**kwargs):
    """带指数退避重试的 OpenAI API 调用。

    当遇到 ``OpenAIError``（如 rate limit、服务不可用）时，自动按
    指数退避策略重试，最长等待 30 秒。
    """
    return openai.ChatCompletion.create(**kwargs)

def _content_to_str(content) -> str:
    """将 API 返回的 content（字符串 / 列表 / 字典）统一转成纯文本字符串。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if part is None:
                continue
            if isinstance(part, str):
                parts.append(part)
                continue
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                    continue
                if isinstance(part.get("content"), str):
                    parts.append(part["content"])
                    continue
                parts.append(json.dumps(part, ensure_ascii=False))
                continue
            parts.append(str(part))
        return "\n".join([p for p in parts if p])
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def chatgpt(
    messages,
    model="gpt-3.5-turbo",
    temperature=1.0,
    max_tokens=1000,
    n=1,
    api_key=None,
    api_base=None,
) -> list:
    """调用 ChatCompletion API，支持去重与自动重试。

    流程：
      1. 按 ``n`` 需求循环请求，直到拿到足够数量的**不同**结果；
      2. 对每条结果提取 Action 行，若 Action 已存在则跳过，避免生成
         同质候选；
      3. 无新结果时降低 temperature 并重试，最多重试 1 次。

    参数:
        messages: OpenAI messages 列表。
        model: 模型名称。
        temperature: 采样温度。
        max_tokens: 最大生成 token 数。
        n: 期望返回的不同结果数量。
        api_key / api_base: 动态覆盖全局配置。

    返回:
        list[str]: 去重后的文本结果列表。
    """
    global completion_tokens, prompt_tokens
    if api_key is not None:
        openai.api_key = api_key
    if api_base is not None:
        openai.api_base = api_base
    outputs = []
    seen_outputs = set()
    actions = set()
    retries = 0  # 记录当前重试次数
    max_retries = 1

    while len(outputs) < n:  # 确保最终返回的结果数量为 n
        if retries > max_retries:
            logging.warning("insufficient_llm_outputs expected=%s actual=%s", n, len(outputs))
            if len(outputs)==0:
                logging.warning("no_valid_llm_output")
                return []
            return outputs

        cnt = min(n - len(outputs), 3)
        res = completions_with_backoff(
            model=model,
            messages=messages,
            temperature=temperature+0.2*retries,
            max_tokens=max_tokens,
            n=cnt
        )
        added_new_result = False  # 标记是否添加了新结果
        for choice in res["choices"]:
            if "content" not in choice["message"]:
                logging.warning("missing_llm_response_content")
                continue
            content = _content_to_str(choice["message"]["content"])
            if not content:
                continue
            if content not in seen_outputs:  # 确保content结果唯一
                action_line = next((line.split(":")[1].strip() for line in content.splitlines() if
                                    line.startswith("Action") and ":" in line), None)
                if action_line:
                    if (action_line not in actions):  # 如果结果中有action只有当action不一样的时候才会把内容加进去
                        actions.add(action_line)
                        seen_outputs.add(content)
                        outputs.append(content)
                        added_new_result = True
                else:  # 如果结果中没有action，只需要确保contnet结果唯一
                    seen_outputs.add(content)
                    outputs.append(content)
                    added_new_result = True

        # 如果没有添加任何新结果，增加重试计数
        if not added_new_result:
            retries += 1

        # 记录 token 使用情况
        usage = res.get("usage") or {}
        completion_tokens += usage.get("completion_tokens", 0) or 0
        prompt_tokens += usage.get("prompt_tokens", 0) or 0

    return outputs


def gpt(
    prompt,
    image_tensor=None,
    image_size=None,
    model_name="gpt-4.1-nano",
    temperature=1.0,
    max_tokens=1000,
    n=1,
    api_key=None,
    api_base=None,
) -> list:
    """高层封装：把 prompt（及可选图片）包装成 messages，调用 ``chatgpt``。

    若传入了 ``image_tensor``，自动构造多模态 content（text + image_url）。
    这是 ``t2agent.models.registry`` 注册时实际使用的默认 client。

    参数:
        prompt: 用户输入文本。
        image_tensor: base64 编码的图片字符串（可选）。
        image_size: 图片尺寸（当前未使用，保留接口统一性）。
        model_name: 模型名称。
        temperature: 采样温度。
        max_tokens: 最大生成 token 数。
        n: 采样数量。
        api_key / api_base: 动态覆盖全局配置。

    返回:
        list[str]: 模型输出文本列表。
    """

    if image_tensor is None:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",
             "content": [
                 {
                     "type": "text",
                     "text": prompt
                 },
                 {
                     "type": "image_url",
                     "image_url": {
                         "url": f"data:image/jpeg;base64,{image_tensor}"
                     }
                 }
             ]
             }
        ]

    return chatgpt(
        messages,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        n=n,
        api_key=api_key,
        api_base=api_base,
    )

def gpt_usage(backend="gpt-4"):
    """统计并估算本次进程累计消耗的 token 与费用。

    参数:
        backend: 模型名称，用于匹配单价（目前仅支持 gpt-4、gpt-3.5-turbo
                 及其 16k 版本）。

    返回:
        dict: {"completion_tokens": int, "prompt_tokens": int, "cost": float}
    """
    global completion_tokens, prompt_tokens
    cost=completion_tokens
    if backend == "gpt-4":
        cost = completion_tokens / 1000 * 0.06 + prompt_tokens / 1000 * 0.03
    elif backend == "gpt-3.5-turbo":
        cost = completion_tokens / 1000 * 0.002 + prompt_tokens / 1000 * 0.0015
    elif backend == "gpt-3.5-turbo-16k":
        cost = completion_tokens / 1000 * 0.004 + prompt_tokens / 1000 * 0.003
    return {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "cost": cost}
