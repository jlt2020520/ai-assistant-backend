# langchain_chatbot.py
"""
LangChain 智能 Agent 系统 (优化版)

整合 Day 1-6 Agent + RAG + Prompt Engineering 知识，升级为完整 Agent 架构。

核心能力:
1. 智能意图路由: 自动判断用户请求类型，路由到正确的处理模块
2. Agent 工具调用: 天气/搜索/计算/待办，带执行前检查和执行后反思
3. RAG 知识库: 基于向量检索的知识问答，含反幻觉指令
4. Agent 记忆: 短期+摘要+长期三层记忆系统
5. 自我反思: 执行前检查(pre-check) + 执行后评估(post-eval)

架构:
用户请求 → _classify_intent() → 意图路由
  ├─ 工具类意图 → _agent_tool_call() → 工具选择→检查→执行→反思→修正
  ├─ 知识库意图 → RAG 模式（检索→增强→生成，含反幻觉）
  └─ 闲聊意图 → 普通对话（AgentMemory 上下文）

模型: ChatZhipuAI (glm-4)
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from dotenv import load_dotenv

from langchain_community.chat_models import ChatZhipuAI
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from memory import AgentMemory
from tools import TOOLS, execute_tool, get_tools_description, get_tool_by_intent

# 加载 .env 文件中的环境变量
# 开发时可将 API Key 写在 .env 文件里，避免硬编码到代码中
load_dotenv()

# =====================================================================
# 日志配置
# =====================================================================
# 日志级别说明:
#   DEBUG   - 开发调试信息（最详细）
#   INFO    - 正常运行信息（生产推荐）
#   WARNING - 警告信息（不影响运行）
#   ERROR   - 错误信息（功能受损）
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("agent")


# =====================================================================
# 类型别名
# =====================================================================
# 使用类型别名让代码更易读，同时也方便 IDE 提供智能提示
ToolCallResult = dict[str, Any]  # {"tool": str, "params": dict, ...}
# {"answer": str, "mode": str, "tool_calls": list}
ChatResult = dict[str, Any]
# {"type": "text"|"mode"|"tool_call"|"done", "content": ...}
StreamEvent = dict[str, Any]


# =====================================================================
# LangChainSmartBot - 智能 Agent 主类
# =====================================================================
class LangChainSmartBot:
    """
    智能 Agent 系统

    设计原则:
    - RAG 回答不进入对话记忆（避免知识库内容污染日常对话）
    - 工具调用结果不进入对话记忆（避免重复信息）
    - 普通对话自动保存记忆，支持上下文理解
    - 长期记忆跨会话保留（用户偏好）

    优化点:
    - 正则表达式预编译，避免每次调用重新编译
    - 规则引擎替代 LLM 做反思判断，节省 token
    - 工具调用拆分为6个独立小方法，降低圈复杂度
    - chat/chat_stream 共用 _resolve_intent/_build_messages 消除重复
    """

    # -----------------------------------------------------------------
    # 类常量（所有实例共享，节省内存）
    # -----------------------------------------------------------------

    # 意图路由表: 意图名称 → {处理模式, 关联工具列表}
    # handler 可选值: "tool"(工具调用) / "rag"(知识库) / "chat"(闲聊)
    INTENTS = {
        "天气查询": {"handler": "tool", "tools": ["weather"]},
        "知识搜索": {"handler": "tool", "tools": ["search"]},
        "数学计算": {"handler": "tool", "tools": ["calculator"]},
        "任务管理": {"handler": "tool", "tools": ["todo_add", "todo_list", "todo_complete"]},
        "知识库问答": {"handler": "rag"},
        "闲聊": {"handler": "chat"},
    }

    # RAG 触发关键词集合（frozenset 查询效率高于 list）
    # 当用户输入包含这些词时，优先路由到知识库模式
    RAG_KEYWORDS = frozenset([
        "公司", "政策", "请假", "报销", "年假", "病假", "制度",
        "文件", "文档", "资料", "内容", "知识库",
        "总结", "概括", "介绍", "说明", "描述",
        "根据", "依据", "参考", "提到", "写道",
    ])

    # 偏好提取触发关键词
    # 仅在用户输入包含这些词时才执行正则匹配，避免无效计算
    PREF_KEYWORDS = frozenset(["我叫", "我喜欢", "我在"])

    # 正则模式预编译（Python 正则编译一次后可复用，提升性能）
    _RE_TOOL_NAME = re.compile(r"工具[：:]\s*(\w+)")
    _RE_JSON = re.compile(r"\{[^{}]*\}")
    _RE_NAME = re.compile(r"我叫(\w+)")
    _RE_LIKE = re.compile(r"我喜欢(.+?)[。，！？\n]")
    _RE_CITY = re.compile(r"我在(\w+)[市省住居]")

    # 工具名白名单（用于校验 LLM 选择的工具是否合法）
    _VALID_TOOL_NAMES = frozenset(TOOLS.keys())

    # -----------------------------------------------------------------
    # 构造函数
    # -----------------------------------------------------------------
    def __init__(self, model: str = "glm-4") -> None:
        """初始化 Agent

        参数:
            model: 智谱AI模型名称，默认 "glm-4"
        """
        # 从环境变量读取 API Key
        api_key = os.getenv("ZHIPU_API_KEY", "")
        if not api_key:
            logger.warning("ZHIPU_API_KEY 未设置，Agent 功能可能不可用")

        # 初始化两个 LLM 实例:
        #   llm               - temperature=0.7，用于对话生成（有创造性）
        #   llm_deterministic - temperature=0.0，用于意图分类、工具选择（稳定）
        self.llm = ChatZhipuAI(
            api_key=api_key, model=model, temperature=0.7
        )
        self.llm_deterministic = ChatZhipuAI(
            api_key=api_key, model=model, temperature=0.0
        )

        # 构建 System Prompt（含当前时间 + CoT + 反幻觉 + 格式要求）
        self.system_message = self._build_system_message()

        # 初始化三层记忆系统
        # max_short_term=6: 短期记忆最多保留6轮对话
        # llm: 用于摘要压缩的 LLM 实例
        self.memory = AgentMemory(max_short_term=6, llm=self.llm_deterministic)

        # 会话统计
        self.session_start = datetime.now()
        self.message_count = 0

        # RAG 知识库函数（初始为 None，_setup_rag() 成功后赋值）
        self.rag_func: Optional[callable] = None
        self._setup_rag()

    # =================================================================
    # System Prompt 构建
    # =================================================================
    def _build_system_message(self) -> SystemMessage:
        """构建 System Prompt

        System Prompt 的设计要点:
        1. 注入当前时间（让 LLM 感知时间上下文）
        2. 核心原则（准确优先、分步思考、用户导向）
        3. 格式要求（Markdown、粗体、列表、段落）
        4. 反幻觉指令（不确定时明确告知，不编造）
        5. 禁止事项（不编造、不给出不确定建议）

        返回:
            SystemMessage: LangChain 系统消息对象
        """
        now = datetime.now()
        weekdays = ["一", "二", "三", "四", "五", "六", "日"]
        current_time = f"{now.strftime('%Y年%m月%d日')} 星期{weekdays[now.weekday()]}"

        content = (
            f"你是一个专业、友好的 AI 助手，今天是{current_time}。\n\n"
            "核心原则:\n"
            "1. 准确优先: 只基于确定的信息回答，不确定时明确告知\n"
            "2. 分步思考: 复杂问题先分析再回答，给出推理过程\n"
            "3. 用户导向: 关注用户真正需要什么，不只是表面问题\n\n"
            "回复格式要求:\n"
            "- 使用 Markdown 格式\n"
            "- 使用 **粗体** 突出关键信息\n"
            "- 适当使用列表和段落让内容更易读\n"
            "- 如果参考资料中没有相关信息，请明确说明'根据现有信息无法回答'\n\n"
            "禁止事项:\n"
            "- 不要编造不存在的信息\n"
            "- 不要给出不确定的建议"
        )
        return SystemMessage(content=content)

    # =================================================================
    # 统一消息构建（消除重复代码）
    # =================================================================
    def _build_messages(self, include_history: bool = True) -> list[BaseMessage]:
        """构建传入 LLM 的完整消息列表

        消息结构: [SystemMessage(含长期偏好)] + [对话历史消息]

        参数:
            include_history: 是否包含对话历史（工具调用时通常设为 False）

        返回:
            list[BaseMessage]: 可直接传给 LLM 的消息列表
        """
        # System Prompt + 长期记忆偏好
        system_content = self.system_message.content
        facts_text = self.memory.get_facts_text()
        if facts_text:
            system_content = f"{system_content}\n\n{facts_text}"

        messages: list[BaseMessage] = [SystemMessage(content=system_content)]
        if include_history:
            messages.extend(self.memory.get_messages())
        return messages

    # =================================================================
    # 意图路由（三层策略：关键词 → RAG关键词 → LLM兜底）
    # =================================================================
    def _classify_intent(self, user_input: str) -> str:
        """意图分类器

        三层策略（性能与精度平衡）:
        1. 关键词快速匹配（O(1)，零 LLM 成本）
           - 遍历每个工具的 keywords 列表
           - 任一关键词命中即返回对应意图
        2. RAG 关键词匹配（O(k)，零 LLM 成本）
           - 用户输入含"公司/政策/请假"等词 → 知识库
        3. LLM 分类兜底（成本高，仅模糊请求触发）
           - 构造分类 prompt 让 LLM 判断
           - 输出不在预定义列表中时回退到"闲聊"

        参数:
            user_input: 用户输入文本

        返回:
            str: 意图名称（如"天气查询"、"闲聊"等）
        """
        # ---- 第一层: 关键词快速匹配 ----
        for intent_name, intent_info in self.INTENTS.items():
            if intent_info.get("handler") != "tool":
                continue
            for tname in intent_info.get("tools", []):
                info = TOOLS.get(tname)
                if info and any(kw in user_input for kw in info.get("keywords", [])):
                    return intent_name

        # ---- 第二层: RAG 关键词匹配 ----
        if self.rag_func and any(kw in user_input for kw in self.RAG_KEYWORDS):
            return "知识库问答"

        # ---- 第三层: LLM 兜底（仅模糊请求） ----
        try:
            prompt = (
                "你是意图分类器。将用户请求分类为以下类别之一:\n"
                + "\n".join(f"- {name}" for name in self.INTENTS)
                + f"\n\n用户请求: {user_input}\n\n只输出类别名称。"
            )
            response = self.llm_deterministic.invoke(
                [HumanMessage(content=prompt)])
            intent = response.content.strip()
            if intent in self.INTENTS:
                return intent
        except Exception as e:
            logger.warning(f"意图分类 LLM 调用失败: {e}")

        return "闲聊"

    # =================================================================
    # Agent 工具调用（拆分为 6 个独立小方法）
    # =================================================================
    def _agent_tool_call(self, user_input: str, intent: str) -> ChatResult:
        """Agent 工具调用主流程

        6 步流水线:
        Step 1: 选择工具和参数（LLM 判断）
        Step 2: 执行前检查（规则引擎，零 LLM 成本）
        Step 3: 执行工具（调用实际函数）
        Step 4: 执行后评估（规则引擎，零 LLM 成本）
        Step 5: 修正/重试（仅在失败时触发）
        Step 6: 生成自然语言回答（LLM 包装）

        参数:
            user_input: 用户原始输入
            intent: 意图分类结果

        返回:
            ChatResult: {"answer": str, "tool_calls": list, "mode": "工具调用"}
        """
        # 根据意图获取候选工具列表
        tool_names = get_tool_by_intent(intent) or list(TOOLS.keys())
        tools_desc = self._format_tools_desc(tool_names)

        # Step 1: LLM 选择工具和参数
        tool_name, params = self._select_tool(user_input, tools_desc)
        tool_calls: list[ToolCallResult] = [
            {"tool": tool_name, "params": params}]

        # Step 2: 执行前检查（规则引擎修正明显错误）
        tool_name, params, corrected = self._pre_check(
            tool_name, params, tools_desc)
        if corrected:
            tool_calls.append(
                {"tool": tool_name, "params": params, "corrected": True})

        # Step 3: 执行工具
        result = execute_tool(tool_name, params)

        # Step 4: 执行后评估（检查是否返回错误信息）
        is_good = self._post_check(tool_name, result)

        # Step 5: 修正（仅在失败时触发，最多一次）
        if not is_good:
            tool_name, params, result = self._retry_tool(
                user_input, tool_name, params, result, tools_desc
            )
            tool_calls.append(
                {"tool": tool_name, "params": params, "retry": True})

        # Step 6: 用 LLM 将工具结果包装成自然语言回答
        answer = self._generate_tool_answer(
            user_input, tool_name, params, result)
        self._maybe_extract_preferences(user_input)

        return {"answer": answer, "tool_calls": tool_calls, "mode": "工具调用"}

    def _format_tools_desc(self, tool_names: list[str]) -> str:
        """格式化工具描述文本（用于 LLM prompt）

        输出示例:
            - weather: 查询指定城市的天气 (参数: {"city": "城市名"})
            - search: 搜索网络信息 (参数: {"query": "搜索词"})
        """
        return "\n".join(
            f"- {name}: {TOOLS[name]['desc']} (参数: {TOOLS[name]['param']})"
            for name in tool_names
        )

    def _select_tool(self, user_input: str, tools_desc: str) -> tuple[str, dict]:
        """让 LLM 选择工具和参数

        Prompt 工程要点:
        - 明确告诉 LLM "用户请求"和"可用工具"
        - 固定输出格式（工具名 + JSON参数），方便正则解析
        - 使用 temperature=0.0 的确定性 LLM，减少随机性

        返回:
            (tool_name, params_dict)
        """
        prompt = (
            f"用户请求: {user_input}\n\n"
            f"可用工具:\n{tools_desc}\n\n"
            "请选择合适的工具并输出参数:\n"
            "工具: <工具名>\n"
            "参数: <JSON格式参数>"
        )
        response = self.llm_deterministic.invoke(
            [HumanMessage(content=prompt)])
        return self._parse_tool_response(response.content)

    def _parse_tool_response(self, text: str, default_tool: str = "search") -> tuple[str, dict]:
        """解析 LLM 返回的工具选择文本

        解析逻辑:
        1. 用正则提取"工具: xxx"中的工具名
        2. 用正则提取 JSON 参数
        3. 任一失败则使用默认值

        参数:
            text: LLM 输出文本
            default_tool: 默认工具名（解析失败时回退）

        返回:
            (tool_name, params_dict)
        """
        tool_match = self._RE_TOOL_NAME.search(text)
        json_match = self._RE_JSON.search(text)

        tool_name = tool_match.group(1) if tool_match else default_tool
        try:
            params = json.loads(json_match.group()) if json_match else {}
        except json.JSONDecodeError:
            params = {}

        return tool_name, params

    # =================================================================
    # 执行前检查（规则引擎，替代 LLM 判断以节省 token）
    # =================================================================
    def _pre_check(self, tool_name: str, params: dict, tools_desc: str) -> tuple[str, dict, bool]:
        """执行前检查 - 用规则引擎替代 LLM 判断

        检查项（按优先级排序）:
        1. 工具名是否在注册表中（防止 LLM 编造不存在的工具）
        2. 参数是否为空（防止传入空 dict 导致工具报错）
        3. 关键参数是否存在（如天气工具必须有 city）

        参数:
            tool_name: LLM 选择的工具名
            params: LLM 生成的参数
            tools_desc: 工具描述文本（重试时传给 LLM）

        返回:
            (corrected_tool, corrected_params, was_corrected)
            was_corrected 为 True 表示本次检查做了修正
        """
        was_corrected = False

        # 检查1: 工具名是否有效（防止 LLM 幻觉出不存在工具）
        if tool_name not in TOOLS:
            logger.info(f"[pre-check] 无效工具名 '{tool_name}'，回退到 search")
            tool_name = "search"
            params = {"query": str(params)} if params else {"query": "通用查询"}
            was_corrected = True

        # 检查2: 参数是否为空（空参数会导致多数工具报错）
        if not params or not isinstance(params, dict):
            logger.info(f"[pre-check] 参数为空，尝试推断默认值")
            params = self._infer_params(tool_name)
            was_corrected = True

        # 检查3: 关键参数缺失时尝试推断
        # 例如天气工具缺少 city，从其他参数值中推断城市名
        param_info = TOOLS[tool_name].get("param", "")
        if "city" in param_info and "city" not in params:
            for k, v in params.items():
                if isinstance(v, str) and len(v) <= 10:
                    params = {"city": v}
                    was_corrected = True
                    break

        return tool_name, params, was_corrected

    def _infer_params(self, tool_name: str) -> dict:
        """根据工具名推断默认参数（兜底策略）

        当 LLM 没有提供参数或参数为空时，使用默认值避免工具报错。
        """
        defaults = {
            "weather": {"city": "北京"},
            "search": {"query": "通用查询"},
            "calculator": {"expression": "0"},
            "todo_add": {"task": "新待办"},
            "todo_list": {},
            "todo_complete": {"task_id": "1"},
        }
        return defaults.get(tool_name, {})

    # =================================================================
    # 执行后评估（规则引擎，替代 LLM 判断以节省 token）
    # =================================================================
    def _post_check(self, tool_name: str, result: str) -> bool:
        """执行后评估 - 用规则判断替代 LLM

        判断工具执行结果是否"成功"。失败信号包括:
        - "[错误"、"[执行错误"、"计算错误"、"未找到"
        - "暂无"（天气查询无该城市数据）
        - "无效的"、"找不到"

        参数:
            tool_name: 执行的工具名
            result: 工具返回结果字符串

        返回:
            bool: True 表示结果正常，False 表示检测到失败信号
        """
        failure_signals = [
            "[错误", "[执行错误", "计算错误", "未找到",
            "暂无", "无效的", "找不到",
        ]
        is_bad = any(sig in result for sig in failure_signals)
        if is_bad:
            logger.info(f"[post-check] 工具 '{tool_name}' 执行结果异常: {result[:60]}")
        return not is_bad

    def _retry_tool(
        self, user_input: str, tool_name: str, params: dict,
        result: str, tools_desc: str
    ) -> tuple[str, dict, str]:
        """工具执行失败后重试

        重试策略:
        1. 特殊处理: weather 查询失败时，自动切换到 search 搜索天气信息
        2. 通用处理: 让 LLM 重新选择工具，可能换用更合适的工具
        3. 兜底: 如果重试仍失败，返回原始结果避免无限循环

        参数:
            user_input: 用户原始请求
            tool_name: 失败的工具名
            params: 失败的参数
            result: 失败的返回结果
            tools_desc: 可用工具描述

        返回:
            (new_tool, new_params, new_result)
        """
        logger.info(f"[retry] 工具 '{tool_name}' 失败，尝试修正")

        # 策略1: weather 查询失败，切换到 search 兜底
        if tool_name == "weather" and "暂无" in result:
            fallback_result = execute_tool(
                "search", {"query": f"{params.get('city', '')}天气"})
            return "search", {"query": f"{params.get('city', '')}天气"}, fallback_result

        # 策略2: 让 LLM 重新选择工具
        retry_prompt = (
            f"任务'{user_input}'执行失败。\n"
            f"失败: {tool_name}({params}) → {result[:100]}\n\n"
            f"可用工具:\n{tools_desc}\n\n"
            "请输出修正:\n工具: <工具名>\n参数: <JSON格式参数>"
        )
        try:
            retry_response = self.llm_deterministic.invoke(
                [HumanMessage(content=retry_prompt)]
            )
            new_tool, new_params = self._parse_tool_response(
                retry_response.content, default_tool=tool_name
            )
            new_result = execute_tool(new_tool, new_params)
            return new_tool, new_params, new_result
        except Exception as e:
            logger.warning(f"[retry] 重试失败: {e}")
            return tool_name, params, result

    def _generate_tool_answer(
        self, user_input: str, tool_name: str, params: dict, result: str
    ) -> str:
        """基于工具执行结果生成自然语言回答

        将结构化的工具结果包装成用户友好的自然语言。
        失败时回退到直接返回原始结果。

        参数:
            user_input: 用户原始请求
            tool_name: 执行的工具名
            params: 工具参数
            result: 工具返回结果

        返回:
            str: 自然语言回答
        """
        answer_prompt = (
            f"用户请求: {user_input}\n"
            f"工具调用: {tool_name}({params})\n"
            f"工具返回: {result}\n\n"
            "请用自然语言给用户一个简洁友好的回答（使用Markdown格式）:"
        )
        try:
            response = self.llm.invoke([HumanMessage(content=answer_prompt)])
            return response.content
        except Exception as e:
            logger.error(f"生成回答失败: {e}")
            return f"工具执行结果: {result}"

    # =================================================================
    # RAG 知识库（检索增强生成）
    # =================================================================
    def _setup_rag(self) -> None:
        """初始化知识库

        流程:
        1. 扫描 files/ 目录下的 .txt 和 .md 文件
        2. 如果没有文件，创建默认示例政策文件
        3. 文本分片（chunk_size=500，overlap=50）
        4. 向量化并构建内存向量库（DocArrayInMemorySearch）
        5. 构建 RAG 回答函数

        异常处理: 任意步骤失败时记录错误，rag_func 设为 None
        """
        files_dir = Path(__file__).parent / "files"
        files_dir.mkdir(exist_ok=True)

        # 扫描支持格式的文件
        all_files = []
        for pattern in ("*.txt", "*.md"):
            all_files.extend(files_dir.glob(pattern))

        # 没有文件时创建默认示例
        if not all_files:
            self._create_default_policy(files_dir)
            all_files = [files_dir / "company_policy.txt"]

        try:
            # 加载所有文档
            documents = []
            for fp in all_files:
                documents.extend(TextLoader(str(fp), encoding="utf-8").load())
                logger.info(f"[RAG] 加载文件: {fp.name}")

            # 文本分片
            # chunk_size: 每个片段最大字符数
            # chunk_overlap: 相邻片段重叠字符数（保证语义连贯）
            # separators: 优先按段落分割，其次按句子、空格
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50,
                separators=["\n\n", "\n", "。", "；", " ", ""]
            )
            texts = splitter.split_documents(documents)

            # 智谱AI embedding 有 64 条上限，超过则截断
            if len(texts) > 60:
                logger.warning(f"[RAG] 片段数 {len(texts)} 超过60，截断")
                texts = texts[:60]

            # 构建向量库
            api_key = os.getenv("ZHIPU_API_KEY")
            if not api_key:
                raise ValueError("ZHIPU_API_KEY 未设置")

            embeddings = ZhipuAIEmbeddings(api_key=api_key)
            vectorstore = DocArrayInMemorySearch.from_documents(
                texts, embeddings)
            self.rag_func = self._create_rag_func(vectorstore)
            logger.info(f"[RAG] 知识库就绪: {len(all_files)} 文件, {len(texts)} 片段")
        except Exception as e:
            logger.error(f"[RAG] 加载失败: {e}")
            self.rag_func = None

    def _create_default_policy(self, files_dir: Path) -> None:
        """创建默认示例政策文件

        当 files/ 目录为空时自动创建，作为演示用途。
        """
        policy_file = files_dir / "company_policy.txt"
        policy_file.write_text(
            "公司请假制度：\n"
            "1. 年假：入职满1年享有5天带薪年假\n"
            "2. 事假：需提前3天申请，无薪\n"
            "3. 病假：需提供医院证明，带薪80%\n"
            "4. 婚假：3天带薪\n\n"
            "公司报销政策：\n"
            "1. 差旅费：实报实销，需提供发票\n"
            "2. 交通费：公交地铁全额报销\n"
            "3. 餐饮费：出差期间每日限额200元\n",
            encoding="utf-8"
        )

    def _create_rag_func(self, vectorstore) -> callable:
        """创建 RAG 回答函数

        RAG Prompt 工程要点:
        1. 明确角色定位（知识库助手）
        2. 反幻觉指令（只基于参考文档，没有就明说）
        3. 引用标注（[1][2]）
        4. 禁止编造

        参数:
            vectorstore: 向量数据库实例

        返回:
            callable: rag_invoke(question, stream=False) 函数
        """
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "你是一个专业的知识库助手。请基于以下参考文档回答问题。\n\n"
             "重要规则:\n"
             "1. 只基于参考文档中的信息回答\n"
             '2. 如果参考文档中没有相关信息，请明确说明"根据现有文档无法回答"\n'
             "3. 引用信息时标注来源编号，如[1][2]\n"
             "4. 不要编造文档中不存在的内容\n\n"
             "参考文档:\n{context}"),
            ("human", "{question}")
        ])

        def format_docs(docs):
            """将检索到的文档格式化为带编号的字符串"""
            return "\n\n".join(f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs))

        def rag_invoke(question: str, stream: bool = False):
            """RAG 回答函数

            参数:
                question: 用户问题
                stream: True 返回流式生成器，False 返回完整字符串
            """
            docs = retriever.invoke(question)
            context = format_docs(docs)
            messages = prompt.format_messages(
                context=context, question=question)

            if stream:
                return self.llm.stream(messages)
            return self.llm.invoke(messages).content

        return rag_invoke

    # =================================================================
    # 偏好提取（条件触发，避免每次对话都执行）
    # =================================================================
    def _maybe_extract_preferences(self, user_input: str) -> None:
        """条件触发偏好提取

        仅在用户输入包含明确偏好声明关键词时才执行正则匹配。
        提取的偏好存入长期记忆，跨会话保留。

        支持提取:
        - 姓名: "我叫张三" → {"姓名": "张三"}
        - 喜好: "我喜欢打篮球" → {"喜好": "打篮球"}
        - 城市: "我在北京住" → {"城市": "北京"}

        参数:
            user_input: 用户输入文本
        """
        # 快速过滤：不含关键词时直接返回
        if not any(kw in user_input for kw in self.PREF_KEYWORDS):
            return

        # 使用预编译正则提取，比字符串 split 更鲁棒
        if (m := self._RE_NAME.search(user_input)):
            self.memory.store_fact("姓名", m.group(1))
            logger.info(f"[偏好] 提取姓名: {m.group(1)}")

        if (m := self._RE_LIKE.search(user_input)):
            self.memory.store_fact("喜好", m.group(1))
            logger.info(f"[偏好] 提取喜好: {m.group(1)}")

        if (m := self._RE_CITY.search(user_input)):
            self.memory.store_fact("城市", m.group(1))
            logger.info(f"[偏好] 提取城市: {m.group(1)}")

    # =================================================================
    # 主对话入口（统一路由，消除 chat/chat_stream 重复逻辑）
    # =================================================================
    def chat(self, user_input: str) -> ChatResult:
        """非流式对话入口

        适合: 命令行交互、后台任务、不需要实时显示的场景

        参数:
            user_input: 用户输入文本

        返回:
            ChatResult: {"answer": str, "mode": str, "tool_calls": list}
        """
        self.message_count += 1
        intent, handler = self._resolve_intent(user_input)

        if handler == "tool":
            return self._agent_tool_call(user_input, intent)

        if handler == "rag" and self.rag_func:
            try:
                answer = self.rag_func(user_input, stream=False)
                return {"answer": answer, "mode": "知识库", "tool_calls": []}
            except Exception as e:
                logger.warning(f"[RAG] 降级为对话: {e}")

        return self._chat_mode(user_input)

    def chat_stream(self, user_input: str) -> Iterator[StreamEvent]:
        """流式对话生成器

        适合: Web 前端 SSE 实时打字机效果
        每次 yield 一个事件字典，前端可实时渲染

        事件类型:
        - {"type": "mode", "content": "工具调用"}     → 显示模式标签
        - {"type": "tool_call", "content": [...]}   → 显示工具调用卡片
        - {"type": "text", "content": "字"}         → 追加显示字符
        - {"type": "done"}                          → 流结束标记

        参数:
            user_input: 用户输入文本

        返回:
            Iterator[StreamEvent]: 事件生成器
        """
        self.message_count += 1
        intent, handler = self._resolve_intent(user_input)

        if handler == "tool":
            # 工具调用结果本身不能流式（需等执行完成），
            # 但可以将最终回答逐字流式返回
            result = self._agent_tool_call(user_input, intent)
            yield {"type": "mode", "content": result["mode"]}
            yield {"type": "tool_call", "content": result["tool_calls"]}
            for char in result["answer"]:
                yield {"type": "text", "content": char}
            yield {"type": "done"}
            return

        if handler == "rag" and self.rag_func:
            yield {"type": "mode", "content": "知识库"}
            try:
                for chunk in self.rag_func(user_input, stream=True):
                    # chunk 可能是 AIMessageChunk 或 str，做兼容处理
                    content = chunk.content if hasattr(
                        chunk, "content") else chunk
                    yield {"type": "text", "content": content}
                yield {"type": "done"}
                return
            except Exception as e:
                logger.warning(f"[RAG] 流式降级: {e}")

        yield {"type": "mode", "content": "对话"}
        for event in self._chat_stream_mode(user_input):
            yield event

    def _resolve_intent(self, user_input: str) -> tuple[str, str]:
        """统一意图解析

        消除 chat() 和 chat_stream() 中重复的意图分类代码。

        参数:
            user_input: 用户输入

        返回:
            (intent, handler) 元组
        """
        intent = self._classify_intent(user_input)
        handler = self.INTENTS.get(intent, {}).get("handler", "chat")
        logger.info(f"[路由] 意图={intent}, 模式={handler}")
        return intent, handler

    def _chat_mode(self, user_input: str) -> ChatResult:
        """普通对话模式（非流式）

        流程:
        1. 保存用户消息到短期记忆
        2. 构建完整消息（System + 历史）
        3. 调用 LLM 生成回答
        4. 保存 AI 回复到短期记忆
        5. 条件提取用户偏好
        """
        self.memory.add_message("user", user_input)
        messages = self._build_messages()

        try:
            response = self.llm.invoke(messages)
            answer = response.content
        except Exception as e:
            logger.error(f"[LLM] 调用失败: {e}")
            answer = "抱歉，服务暂时不可用，请稍后再试。"

        self.memory.add_message("ai", answer)
        self._maybe_extract_preferences(user_input)
        return {"answer": answer, "mode": "对话", "tool_calls": []}

    def _chat_stream_mode(self, user_input: str) -> Iterator[StreamEvent]:
        """普通对话模式（流式）

        与非流式模式的区别:
        - 使用 llm.stream() 而非 llm.invoke()
        - 逐个 chunk yield，前端可实时显示
        - 需要累积 full_response 再保存到记忆
        """
        self.memory.add_message("user", user_input)
        messages = self._build_messages()

        full_response = ""
        try:
            for chunk in self.llm.stream(messages):
                content = chunk.content
                full_response += content
                yield {"type": "text", "content": content}
        except Exception as e:
            logger.error(f"[LLM] 流式调用失败: {e}")
            yield {"type": "text", "content": "抱歉，服务暂时不可用。"}

        self.memory.add_message("ai", full_response)
        self._maybe_extract_preferences(user_input)
        yield {"type": "done"}

    # =================================================================
    # 会话管理
    # =================================================================
    def reset_conversation(self) -> str:
        """重置对话

        清空短期记忆，但保留长期偏好（用户姓名、喜好、城市等）。
        适合: 用户想"换个话题"但不想丢失已识别的偏好。
        """
        self.memory.new_session()
        self.message_count = 0
        self.session_start = datetime.now()
        return "对话历史已清空（偏好已保留）"

    def clear_all(self) -> str:
        """完全清空

        清空短期记忆 + 长期偏好 + 摘要。
        适合: 全新用户或测试场景。
        """
        self.memory.clear()
        self.message_count = 0
        self.session_start = datetime.now()
        return "所有记忆和偏好已清空"

    def save_conversation(self, filename: Optional[str] = None) -> str:
        """保存对话历史到 JSON 文件

        保存内容:
        - 会话开始时间
        - 消息数量统计
        - 完整对话历史（短期记忆）
        - 长期偏好键值对
        - 摘要内容

        参数:
            filename: 可选，自定义文件名

        返回:
            str: 保存成功提示信息
        """
        if filename is None:
            filename = f"langchain_chat_{self.session_start.strftime('%Y%m%d_%H%M%S')}.json"

        data = {
            "session_start": self.session_start.isoformat(),
            "message_count": self.message_count,
            "memory": [
                {"role": type(m).__name__, "content": m.content}
                for m in self.memory.get_messages()
            ],
            "long_term": dict(self.memory.long_term),
            "summary": self.memory.summary,
        }
        Path(filename).write_text(json.dumps(
            data, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"对话已保存到：{filename}"

    def show_stats(self) -> dict:
        """显示会话统计信息

        返回:
            dict: {
                "duration_minutes": 会话时长（分钟）,
                "message_count": 消息总数,
                "memory_length": 短期记忆消息数,
                "long_term_facts": 长期偏好数量,
                "has_summary": 是否有摘要,
            }
        """
        duration = datetime.now() - self.session_start
        return {
            "duration_minutes": duration.seconds // 60,
            "message_count": self.message_count,
            "memory_length": len(self.memory.get_messages()),
            "long_term_facts": len(self.memory.long_term),
            "has_summary": bool(self.memory.summary),
        }

    def get_preferences(self) -> dict:
        """获取用户偏好（长期记忆）

        返回:
            dict: {"姓名": "xxx", "喜好": "xxx", "城市": "xxx"}
        """
        return dict(self.memory.long_term)


# =====================================================================
# 命令行运行
# =====================================================================
def run_chatbot() -> None:
    """命令行交互模式

    用法:
        python langchain_chatbot.py

    命令:
        quit  - 退出并显示统计
        reset - 重置对话（保留偏好）
        clear - 完全清空（包括偏好）
        save  - 保存对话到 JSON
        stats - 显示当前统计
    """
    print("=" * 50)
    print("LangChain 智能 Agent 系统")
    print("=" * 50)
    print("功能: 智能路由 | 工具调用 | RAG知识库 | 三层记忆 | 自我反思")
    print("命令: quit / reset / save / stats / clear")
    print("=" * 50)

    bot = LangChainSmartBot()

    while True:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd == "quit":
            print(f"会话统计: {bot.show_stats()}")
            break
        if cmd == "reset":
            print(bot.reset_conversation())
            continue
        if cmd == "clear":
            print(bot.clear_all())
            continue
        if cmd == "save":
            print(bot.save_conversation())
            continue
        if cmd == "stats":
            print(bot.show_stats())
            continue

        result = bot.chat(user_input)
        mode_label = {"工具调用": "[工具]", "知识库": "[知识库]",
                      "对话": ""}.get(result["mode"], "")
        print(f"AI {mode_label}: {result['answer']}")


if __name__ == "__main__":
    run_chatbot()
