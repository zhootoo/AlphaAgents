"""运行期配置：加载 .env、读取环境变量并做最小化校验。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .llm import DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class ConfigError(RuntimeError):
    """配置缺失或非法时抛出。"""


def load_env_file(path: Path = DEFAULT_ENV_FILE) -> None:
    """极简 .env 解析（避免引入额外依赖）；已存在的环境变量优先。"""
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, _, value = line.partition("=")
        value = value.strip().strip("\"'")
        if key.strip() and value:
            os.environ.setdefault(key.strip(), value)


def _read(name: str, *aliases: str) -> str | None:
    """读取环境变量，跳过空值与 YOUR_xxx 占位符。"""
    for key in (name, *aliases):
        value = (os.environ.get(key) or "").strip()
        if value and not value.upper().startswith("YOUR_"):
            return value
    return None


@dataclass(frozen=True)
class Settings:
    """一次运行所需的全部配置。"""

    api_key: str
    tavily_api_key: str
    model_id: str = DEFAULT_OPENAI_MODEL
    base_url: str = DEFAULT_OPENAI_BASE_URL
    max_iterations: int = 5
    temperature: float = 1.0
    max_tokens: int = 4096

    @classmethod
    def from_env(
        cls,
        env_file: Path = DEFAULT_ENV_FILE,
        *,
        max_iterations: int | None = None,
        model_id: str | None = None,
        base_url: str | None = None,
    ) -> "Settings":
        load_env_file(env_file)

        # DeepSeek 用 DEEPSEEK_API_KEY，OpenAI 用 OPENAI_API_KEY，二者等价
        api_key = _read("DEEPSEEK_API_KEY", "OPENAI_API_KEY")
        tavily_api_key = _read("TAVILY_API_KEY")

        missing = [
            name
            for name, value in (
                ("DEEPSEEK_API_KEY 或 OPENAI_API_KEY", api_key),
                ("TAVILY_API_KEY", tavily_api_key),
            )
            if not value
        ]
        if missing:
            raise ConfigError(
                "缺少必要配置: "
                + ", ".join(missing)
                + f"\n请复制 {DEFAULT_ENV_FILE.with_suffix('.example')} 为 .env 并填写对应值。"
            )

        return cls(
            api_key=api_key,
            tavily_api_key=tavily_api_key,
            model_id=model_id or _read("OPENAI_MODEL_ID") or DEFAULT_OPENAI_MODEL,
            base_url=base_url or _read("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL,
            max_iterations=max_iterations or int(_read("AGENT_MAX_ITERATIONS") or 5),
            temperature=float(_read("OPENAI_TEMPERATURE") or 1.0),
            max_tokens=int(_read("OPENAI_MAX_TOKENS") or 4096),
        )

    def summary(self) -> str:
        """启动时打印的配置摘要（密钥已脱敏）。"""
        masked = f"{self.api_key[:4]}***{self.api_key[-4:]}" if len(self.api_key) > 8 else "***"
        return (
            f"model={self.model_id} | base_url={self.base_url} | api_key={masked} | "
            f"max_iterations={self.max_iterations}"
        )
