"""进程级 LLM client 注册中心，支持按角色分离模型。

默认行为简单：如果只调用 ``set_llm(client)``，则所有角色共用同一个
client。当实验需要不同阶段使用不同模型时，可为各角色单独注册：

    set_llm(actor_client, role="actor")
    set_llm(judge_client, role="judge")
    set_llm(vqa_client, role="vqa")
    set_llm(reflection_client, role="reflection")

随后通过 ``llm(prompt, role="judge")`` 或下方快捷函数调用。
未显式配置的角色会自动回退到 actor client。
"""

from typing import Any, Callable, Dict, Optional


DEFAULT_ROLE = "actor"
ROLE_ALIASES = {
    None: DEFAULT_ROLE,
    "": DEFAULT_ROLE,
    "default": DEFAULT_ROLE,
    "main": DEFAULT_ROLE,
    "generator": DEFAULT_ROLE,
    "generation": DEFAULT_ROLE,
    "value": "judge",
    "reward": "judge",
    "evaluator": "judge",
    "vision": "vqa",
    "self_reflection": "reflection",
}

_clients: Dict[str, Callable[..., Any]] = {}


def normalize_role(role: Optional[str]) -> str:
    """将角色别名归一化为标准名称。

    例如："value" / "reward" / "evaluator" → "judge"；
          "vision" → "vqa"；"self_reflection" → "reflection"。
    """
    key = str(role or "").strip().lower()
    return ROLE_ALIASES.get(key, key or DEFAULT_ROLE)


def set_llm(client: Callable[..., Any], role: Optional[str] = DEFAULT_ROLE) -> None:
    """为指定角色安装 LLM client。

    ``role`` 默认为 ``actor``。只传一个 client 时，所有未单独配置的
    角色都会回退到这个 actor client。
    """
    _clients[normalize_role(role)] = client


def set_role_llms(clients: Dict[str, Callable[..., Any]]) -> None:
    """批量注册多个角色的 LLM client。"""
    for role, client in clients.items():
        set_llm(client, role=role)


def get_llm(role: Optional[str] = DEFAULT_ROLE) -> Callable[..., Any]:
    """获取指定角色的 LLM client。

    若该角色未显式配置，自动回退到 actor client，使
    "所有阶段用同一模型" 成为默认行为。
    """
    role_name = normalize_role(role)
    if role_name in _clients:
        return _clients[role_name]
    if DEFAULT_ROLE in _clients:
        return _clients[DEFAULT_ROLE]
    raise RuntimeError(
        "LLM client not configured. Call set_llm(...) at your entry point "
        "(typically lats_search) before invoking any module that uses llm()."
    )


def llm(*args, role: Optional[str] = DEFAULT_ROLE, **kwargs):
    """调用已注册的角色 client，透传所有参数。"""
    return get_llm(role)(*args, **kwargs)


def actor_llm(*args, **kwargs):
    """快捷调用：使用 actor role 的 LLM（生成候选动作）。"""
    return llm(*args, role="actor", **kwargs)


def judge_llm(*args, **kwargs):
    """快捷调用：使用 judge role 的 LLM（评估价值与 reward）。"""
    return llm(*args, role="judge", **kwargs)


def vqa_llm(*args, **kwargs):
    """快捷调用：使用 vqa role 的 LLM（视觉问答）。"""
    return llm(*args, role="vqa", **kwargs)


def reflection_llm(*args, **kwargs):
    """快捷调用：使用 reflection role 的 LLM（生成反思提示）。"""
    return llm(*args, role="reflection", **kwargs)


def configured_roles() -> Dict[str, Callable[..., Any]]:
    """返回已配置角色的浅拷贝（用于诊断或测试）。"""
    return dict(_clients)


def reset() -> None:
    """清空注册表。主要用于测试隔离。"""
    _clients.clear()
