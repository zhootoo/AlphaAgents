"""LLM 客户端封装：通过 OpenAI 兼容接口调用 DeepSeek 等模型。"""

from __future__ import annotations

import logging
from typing import Protocol

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_MODEL = "deepseek-flash"
DEFAULT_OPENAI_BASE_URL = "https://api.deepseek.com"


class LLMError(RuntimeError):
    """调用大模型失败时抛出。"""


class LLMClient(Protocol):
    """智能体只依赖这一个能力，便于替换任意实现。"""

    def generate(self, prompt: str, system_prompt: str) -> str: ...


class OpenAICompatibleClient:
    """通用客户端：默认调用 DeepSeek，也可对接 OpenAI、Ollama、vLLM 等。"""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        timeout: float = 60.0,
        reasoning_effort: str = "low",
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def generate(self, prompt: str, system_prompt: str) -> str:
        """发送一轮对话并返回模型回复的正文。"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        # 打印本次请求体，便于观察上下文如何累积
        for message in messages:
            print(f"[LLM 请求 | {message['role']}]\n{message['content']}\n")
        print("-" * 60)

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                stream=False,
            )
        except Exception as exc:  # 网络、鉴权、限流等异常统一收敛
            raise LLMError(f"调用大模型失败: {exc}") from exc
        
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise LLMError("模型返回了空内容")
        return content
