"""t2agent — LATS-MCTS multimodal fake-news detection agent.

权威依赖与版本声明见根目录 ``pyproject.toml``。本文件只暴露包级常量。
"""

# 版本号优先从已安装的包元数据读取（``pip install -e .`` 后可用），
# 拿不到时回退到 ``pyproject.toml`` 同步的硬编码值。
try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("t2agent")
except Exception:  # 包未安装时（裸 sys.path 用法），回退到硬编码
    __version__ = "0.1.0"

__all__ = ["__version__"]
