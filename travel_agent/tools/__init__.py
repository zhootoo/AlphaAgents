"""工具集入口：导入即完成注册。"""

from .attraction import get_attraction
from .registry import ToolRegistry, registry
from .weather import get_weather

__all__ = ["ToolRegistry", "registry", "get_attraction", "get_weather"]
