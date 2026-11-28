"""工具注册表：新增工具只需加 @registry.register 装饰器。"""

from __future__ import annotations

from typing import Callable

ToolFunc = Callable[..., str]


class ToolRegistry:
    """维护工具名到实现函数的映射，供智能体按 Action 名称调度。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolFunc] = {}

    def register(self, func: ToolFunc) -> ToolFunc:
        name = func.__name__
        if name in self._tools:
            raise ValueError(f"工具重复注册: {name}")
        self._tools[name] = func
        return func

    def get(self, name: str) -> ToolFunc | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools


registry = ToolRegistry()
