"""
Agent 记忆系统模块

整合 Day 3 Agent 记忆系统知识，提供三种记忆：
- 短期记忆: 最近 N 轮对话，超限自动压缩
- 摘要记忆: 早期对话的压缩摘要，保留关键信息
- 长期记忆: 用户偏好、重要事实（键值对存储），跨会话保留

与原 SimpleMemory 的区别：
- SimpleMemory 只存消息列表，无压缩、无长期记忆
- AgentMemory 自动压缩、持久化偏好、区分会话级和全局级记忆
"""

from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.chat_models import ChatZhipuAI
import os


class AgentMemory:
    """
    Agent 记忆管理器

    管理三种记忆:
    - 短期记忆: 最近 N 轮对话（LangChain Message 对象列表）
    - 摘要记忆: 早期对话的压缩摘要（字符串）
    - 长期记忆: 用户偏好、重要事实（键值对存储）

    设计原则:
    1. 短期记忆窗口有限，超限时自动压缩为摘要
    2. 摘要记忆保留关键信息，不会无限增长
    3. 长期记忆跨会话保留，用于记住用户偏好
    4. new_session() 只清短期和摘要，保留长期（跨会话）
    5. clear() 完全清空所有记忆
    """

    def __init__(self, max_short_term=6, llm=None):
        """
        初始化记忆管理器

        参数:
            max_short_term: 短期记忆保留的最大轮数（1轮=1条用户+1条AI）
            llm: LangChain LLM 实例，用于生成摘要（可选，不传则用默认模型）
        """
        self.max_short_term = max_short_term
        self.short_term = []       # [HumanMessage/AIMessage, ...]
        self.summary = ""          # 早期对话的摘要
        self.long_term = {}        # {key: value} 用户偏好和重要事实

        # 用于生成摘要的 LLM
        if llm:
            self.llm = llm
        else:
            self.llm = ChatZhipuAI(
                api_key=os.getenv('ZHIPU_API_KEY'),
                model="glm-4",
                temperature=0.0,
                max_tokens=100,
            )

    def add_message(self, role, content):
        """
        添加一条对话记录

        参数:
            role: 'user' 或 'ai'
            content: 消息内容

        自动压缩: 当短期记忆超过 max_short_term * 2 条时触发压缩
        """
        if role == 'user':
            self.short_term.append(HumanMessage(content=content))
        else:
            self.short_term.append(AIMessage(content=content))

        # 如果超过限制，生成摘要并压缩
        if len(self.short_term) > self.max_short_term * 2:
            self._compress()

    def _compress(self):
        """
        将早期对话压缩为摘要

        策略: 取最早的 2 轮对话（4条消息），用 LLM 生成50字以内摘要
        """
        # 取最早的 2 轮对话
        old_messages = self.short_term[:4]
        self.short_term = self.short_term[4:]

        dialog_text = "\n".join(
            f"{'用户' if isinstance(m, HumanMessage) else 'AI'}: {m.content[:80]}"
            for m in old_messages
        )

        prompt = (
            "请对以下对话进行摘要，保留关键信息（用户意图、重要事实、结论），"
            "50字以内:\n\n" + dialog_text
        )

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            new_summary = response.content.strip()
        except Exception:
            # LLM 调用失败时，用简单的截断作为摘要
            new_summary = dialog_text[:50] + "..."

        if self.summary:
            # 摘要拼接，保留历史信息
            self.summary = self.summary + "; " + new_summary
            # 防止摘要无限增长，超过500字时再次压缩
            if len(self.summary) > 500:
                self._compress_summary()
        else:
            self.summary = new_summary

    def _compress_summary(self):
        """将过长的摘要再次压缩"""
        try:
            prompt = (
                "请将以下历史摘要压缩为100字以内，保留最关键的信息:\n\n"
                + self.summary
            )
            response = self.llm.invoke([HumanMessage(content=prompt)])
            self.summary = response.content.strip()
        except Exception:
            self.summary = self.summary[:100] + "..."

    def store_fact(self, key, value):
        """
        存储长期记忆（用户偏好、重要事实）

        参数:
            key: 偏好键，如"姓名"、"喜好"、"城市"
            value: 偏好值
        """
        self.long_term[key] = value

    def get_facts_text(self):
        """
        获取长期记忆的文本表示（用于注入 Prompt）

        返回:
            str: 格式化的偏好文本，如果无偏好返回空字符串
        """
        if not self.long_term:
            return ""
        items = "\n".join(f"  - {k}: {v}" for k, v in self.long_term.items())
        return f"用户已知偏好:\n{items}"

    def get_messages(self):
        """
        获取短期记忆的 LangChain Message 列表

        用于直接传入 LLM 的 invoke/stream 方法
        """
        return self.short_term

    def get_context(self):
        """
        获取完整的对话上下文文本（摘要 + 短期记忆 + 长期偏好）

        用于构建 Prompt 的上下文部分
        """
        parts = []
        if self.summary:
            parts.append(f"[历史摘要] {self.summary}")
        if self.long_term:
            parts.append(self.get_facts_text())
        if self.short_term:
            for msg in self.short_term:
                role = "用户" if isinstance(msg, HumanMessage) else "AI"
                parts.append(f"{role}: {msg.content}")
        return "\n".join(parts)

    def new_session(self):
        """
        开始新会话 - 只清短期记忆和摘要，保留长期记忆

        场景: 用户点击"新对话"，但偏好（姓名、喜好等）需要保留
        """
        self.short_term = []
        self.summary = ""

    def clear(self):
        """
        完全清空所有记忆（包括长期记忆）

        场景: 用户明确要求"忘记我的一切"
        """
        self.short_term = []
        self.summary = ""
        self.long_term = {}
