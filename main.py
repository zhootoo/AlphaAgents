"""智能旅行助手 —— 命令行入口（OpenAI 兼容接口，默认 DeepSeek）。

准备:
    1. uv venv; uv pip install -r requirements.txt
    2. 复制 .env.example 为 .env，填入 DEEPSEEK_API_KEY 与 TAVILY_API_KEY

用法:
    python main.py
    python main.py -q "帮我查一下杭州天气并推荐景点" --max-iterations 10
    python main.py -v          # 打开调试日志（含模型思考过程）
"""

from __future__ import annotations

import argparse
import logging
import sys

from travel_agent import (
    AgentStep,
    ConfigError,
    OpenAICompatibleClient,
    Settings,
    TravelAgent,
)
from travel_agent.tools import registry

DEFAULT_QUESTION = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
SEPARATOR = "=" * 60


def build_agent(args: argparse.Namespace) -> tuple[TravelAgent, Settings]:
    settings = Settings.from_env(
        max_iterations=args.max_iterations,
        model_id=args.model,
        base_url=args.base_url,
    )
    llm = OpenAICompatibleClient(
        api_key=settings.api_key,
        model=settings.model_id,
        base_url=settings.base_url,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )
    agent = TravelAgent(llm=llm, tools=registry, max_iterations=settings.max_iterations)
    return agent, settings


def print_step(step: AgentStep) -> None:
    print(f"--- 循环 {step.iteration} ---\n")
    print(step.llm_output)
    if step.observation:
        print(f"\nObservation: {step.observation}")
    print(SEPARATOR)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="智能旅行助手智能体（OpenAI 兼容接口 / DeepSeek）")
    parser.add_argument("-q", "--question", default=DEFAULT_QUESTION, help="用户请求内容")
    parser.add_argument("--max-iterations", type=int, default=None, help="最大循环次数")
    parser.add_argument("--model", default=None, help="覆盖 OPENAI_MODEL_ID")
    parser.add_argument("--base-url", default=None, help="覆盖 OPENAI_BASE_URL")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        agent, settings = build_agent(args)
    except ConfigError as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 2

    print(f"配置: {settings.summary()}")
    print(f"可用工具: {', '.join(registry.names())}")
    print(f"用户输入: {args.question}\n{SEPARATOR}")

    result = agent.run(args.question, on_step=print_step)

    if result.success:
        print(f"任务完成，最终答案:\n{result.answer}")
        return 0

    print(f"任务失败: {result.answer}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
