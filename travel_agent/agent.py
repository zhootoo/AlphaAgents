"""ReAct 主循环：Thought -> Action -> Observation 迭代直至 Finish。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable

from .llm import LLMClient, LLMError
from .prompts import AGENT_SYSTEM_PROMPT
from .tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# 只保留第一组 Thought-Action，丢弃模型多输出的内容
_THOUGHT_ACTION_RE = re.compile(
    r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|$)",
    re.DOTALL,
)
_THOUGHT_RE = re.compile(r"Thought:\s*(.*?)(?=\n\s*Action:|$)", re.DOTALL)
_ACTION_RE = re.compile(r"Action:\s*(.+)", re.DOTALL)
_FINISH_RE = re.compile(r"Finish\[\s*(.*)\s*\]", re.DOTALL)
# 允许模型在函数名前多写「调用工具：」等前缀，只捕获真正的调用部分
_TOOL_CALL_RE = re.compile(r"([A-Za-z_]\w*)\s*\((.*)\)", re.DOTALL)
# 兼容中文全角引号
_ARG_RE = re.compile(r"(\w+)\s*=\s*[\"'“”]([^\"'“”]*)[\"'“”]")


@dataclass
class AgentStep:
    """单轮循环的完整轨迹，便于调试与展示。"""

    iteration: int
    thought: str = ""
    action: str = ""
    observation: str = ""
    llm_output: str = ""


@dataclass
class AgentResult:
    """一次任务执行的最终结果。"""

    answer: str
    success: bool
    steps: list[AgentStep] = field(default_factory=list)


class TravelAgent:
    """基于 Thought-Action-Observation 范式的极简智能体。"""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        max_iterations: int = 10,
        system_prompt: str = AGENT_SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_iterations = max_iterations
        self.system_prompt = system_prompt

    def run(
        self,
        user_prompt: str,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentResult:
        """执行任务；每完成一轮循环回调 on_step（用于实时输出）。"""
        history: list[str] = [f"用户请求: {user_prompt}"]
        steps: list[AgentStep] = []

        for iteration in range(1, self.max_iterations + 1):
            try:
                llm_output = self.llm.generate("\n".join(history), self.system_prompt)
            except LLMError as exc:
                logger.error("%s", exc)
                return AgentResult(answer=str(exc), success=False, steps=steps)

            llm_output = self._truncate(llm_output)

            step = self._parse(llm_output, iteration)
            steps.append(step)
            history.append(llm_output)

            if self._is_finish(step.action):
                step.observation = "任务完成"
                if on_step:
                    on_step(step)
                match = _FINISH_RE.search(step.action)
                answer = match.group(1) if match else step.action[len("Finish") :].strip(" []:：")
                return AgentResult(answer=answer, success=True, steps=steps)

            step.observation = self._execute(step.action)
            history.append(f"Observation: {step.observation}")

            if on_step:
                on_step(step)

        message = f"已达到最大循环次数 {self.max_iterations}，任务未完成。"
        logger.warning(message)
        return AgentResult(answer=message, success=False, steps=steps)

    # ------------------------------------------------------------------ 内部实现

    @staticmethod
    def _truncate(text: str) -> str:
        match = _THOUGHT_ACTION_RE.search(text)
        if match:
            return match.group(1).strip()
        return text.strip()

    @staticmethod
    def _parse(llm_output: str, iteration: int) -> AgentStep:
        thought = _THOUGHT_RE.search(llm_output)
        action = _ACTION_RE.search(llm_output)
        return AgentStep(
            iteration=iteration,
            thought=thought.group(1).strip() if thought else "",
            action=action.group(1).strip() if action else "",
            llm_output=llm_output,
        )

    @staticmethod
    def _is_finish(action: str) -> bool:
        return action.startswith("Finish")

    def _execute(self, action: str) -> str:
        if not action:
            return (
                "错误: 未能解析到 Action 字段。请确保回复严格遵循 "
                "'Thought: ... Action: ...' 的格式。"
            )

        call = _TOOL_CALL_RE.search(action)
        if not call:
            return f"错误: 无法解析 Action '{action}'，格式应为 function_name(arg=\"value\")"

        tool_name, args_str = call.group(1), call.group(2)
        tool = self.tools.get(tool_name)
        if tool is None:
            return f"错误: 未定义的工具 '{tool_name}'，可用工具: {', '.join(self.tools.names())}"

        kwargs = dict(_ARG_RE.findall(args_str))
        logger.debug("执行工具 %s(%s)", tool_name, kwargs)

        try:
            return tool(**kwargs)
        except TypeError as exc:
            return f"错误: 工具 '{tool_name}' 参数不匹配 - {exc}"
        except Exception as exc:  # 工具内部异常不应中断主循环
            logger.exception("工具 %s 执行异常", tool_name)
            return f"错误: 工具 '{tool_name}' 执行失败 - {exc}"
