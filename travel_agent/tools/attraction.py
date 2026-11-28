"""景点推荐工具：基于 Tavily Search API 检索实时推荐。"""

from __future__ import annotations

import logging
import os

from tavily import TavilyClient

from .registry import registry

logger = logging.getLogger(__name__)


@registry.register
def get_attraction(city: str, weather: str) -> str:
    """根据城市和天气搜索推荐的旅游景点。"""
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key or api_key.upper().startswith("YOUR_"):
        return "错误:未配置 TAVILY_API_KEY 环境变量。"

    client = TavilyClient(api_key=api_key)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"

    try:
        response = client.search(query=query, search_depth="basic", include_answer=True)
    except Exception as exc:
        logger.exception("Tavily 搜索失败")
        return f"错误:执行 Tavily 搜索时出现问题 - {exc}"

    if response.get("answer"):
        return response["answer"]

    formatted = [
        f"- {item['title']}: {item.get('content', '')}"
        for item in response.get("results", [])
    ]
    if not formatted:
        return "抱歉，没有找到相关的旅游景点推荐。"
    return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted)
