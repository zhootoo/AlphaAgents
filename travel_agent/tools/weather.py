"""天气工具：调用免费的 wttr.in 服务获取实时天气。"""

from __future__ import annotations

import requests

from .registry import registry

WEATHER_URL_TEMPLATE = "https://wttr.in/{city}?format=j1"


@registry.register
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。
    city:城市名，只能为英文，比如：beijing,hangzhou,lishui
    """
    city = city.strip()

    # wttr.in 需要英文/拼音地名，中文会解析失败，直接提示模型重试
    if not city.isascii():
        return (
            f"错误: 城市名 '{city}' 无法识别，必须使用英文或拼音（例如 lishui、hangzhou），"
            "请去掉“市/县/区”后缀后重新调用。"
        )

    url = WEATHER_URL_TEMPLATE.format(city=city)

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json()

        current = data["current_condition"][0]
        weather_desc = current["weatherDesc"][0]["value"]
        temp_c = current["temp_C"]
        return f"{city}当前天气:{weather_desc}，气温{temp_c}摄氏度"

    except requests.exceptions.RequestException as exc:
        return f"错误:查询天气时遇到网络问题 - {exc}"
    except (KeyError, IndexError) as exc:
        return f"错误:解析天气数据失败，可能是城市名称无效 - {exc}"
