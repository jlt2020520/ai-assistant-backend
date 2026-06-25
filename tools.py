"""
Agent 工具定义模块

整合 Day 1-6 Agent 工具调用知识，提供：
- 天气查询工具（模拟数据）
- 知识搜索工具（模拟数据）
- 安全数学计算工具
- 待办事项管理器

核心原则（来自 Day 1）:
- 工具描述 = Prompt，LLM 通过读描述来决定是否调用
- 描述越精确，Agent 工具选择越准确
- 每个工具必须有清晰、不重叠的用途描述
"""

import re
from datetime import datetime


# =====================================================================
# 工具实现
# =====================================================================

def weather_tool(city):
    """
    查询城市天气（模拟数据）

    参数:
        city: 中国城市名，如"北京"、"上海"
    返回:
        天气信息字符串
    """
    weather_db = {
        "北京": "晴天，25°C",
        "上海": "多云，22°C",
        "广州": "小雨，28°C",
        "西安": "小雨，20°C",
        "深圳": "多云，30°C",
        "成都": "阴天，18°C",
    }
    return weather_db.get(city, f"暂无{city}的天气数据")


def search_tool(query):
    """
    搜索知识（模拟数据）

    参数:
        query: 搜索关键词
    返回:
        搜索结果字符串
    """
    knowledge = {
        "Python": "Python 是一种高级编程语言，由 Guido van Rossum 于1991年创建。以简洁优雅的语法著称，广泛用于Web开发、数据分析、AI等领域。",
        "LangChain": "LangChain 是一个用于开发 LLM 应用的框架，支持链式调用、记忆管理、RAG检索增强生成等功能。",
        "Docker": "Docker 是一个开源的容器化平台，让应用可以打包成容器运行，实现'一次构建，到处运行'。",
        "Kubernetes": "Kubernetes (K8s) 是 Google 开源的容器编排系统，用于自动部署、扩展和管理容器化应用。",
        "FastAPI": "FastAPI 是一个高性能的 Python Web 框架，基于类型提示自动生成 API 文档，支持异步编程。",
        "React": "React 是 Facebook 开源的前端框架，使用组件化和虚拟 DOM 实现高效的用户界面开发。",
    }
    # 模糊匹配：如果 query 中包含知识库的 key，返回对应信息
    for key, value in knowledge.items():
        if key in query:
            return value
    return f"未找到关于'{query}'的信息。"


def calculator_tool(expression):
    """
    安全数学计算工具

    参数:
        expression: 数学表达式，如 "3*25" 或 "500*2+200*2"
    返回:
        计算结果字符串
    """
    try:
        # 安全校验：只允许数字、运算符、括号、空格、小数点
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return "错误：表达式包含非法字符，只支持数字和基本运算符(+-*/)"
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except Exception as e:
        return f"计算错误: {e}"


class TodoManager:
    """
    待办事项管理器

    整合 Day 7 个人助理的任务管理功能，支持：
    - 添加待办（带优先级）
    - 查看待办列表
    - 完成待办
    """

    def __init__(self):
        self.todos = []

    def add(self, task, priority="中"):
        """
        添加待办事项

        参数:
            task: 任务内容
            priority: 优先级（高/中/低），默认"中"
        返回:
            添加结果字符串
        """
        # 限制优先级取值
        if priority not in ("高", "中", "低"):
            priority = "中"
        todo = {
            "id": len(self.todos) + 1,
            "task": task,
            "priority": priority,
            "status": "未完成",
            "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        self.todos.append(todo)
        return f"已添加待办: [{priority}] {task} (ID:{todo['id']})"

    def list_todos(self):
        """查看待办列表"""
        if not self.todos:
            return "暂无待办事项"
        result = "待办列表:\n"
        for todo in self.todos:
            status_icon = "✅" if todo["status"] == "已完成" else "⬜"
            result += f"  {status_icon} {todo['id']}. [{todo['priority']}] {todo['task']} ({todo['status']})\n"
        return result.strip()

    def complete(self, task_id):
        """
        完成待办事项

        参数:
            task_id: 待办ID（整数或数字字符串）
        返回:
            完成结果字符串
        """
        try:
            tid = int(task_id)
        except (ValueError, TypeError):
            return f"无效的待办ID: {task_id}，请输入数字"

        for todo in self.todos:
            if todo["id"] == tid:
                todo["status"] = "已完成"
                return f"已完成: {todo['task']}"
        return f"找不到 ID 为 {tid} 的待办"


# 全局待办管理器实例
todo_manager = TodoManager()


# =====================================================================
# 工具注册表
# =====================================================================

TOOLS = {
    "weather": {
        "func": weather_tool,
        "desc": "查询中国城市天气，返回天气状况和温度",
        "param": '{"city": "城市名"}',
        "keywords": ["天气", "气温", "下雨", "晴天", "多云", "多少度"],
    },
    "search": {
        "func": search_tool,
        "desc": "搜索技术知识，支持 Python、LangChain、Docker 等关键词",
        "param": '{"query": "搜索关键词"}',
        "keywords": ["是什么", "什么是", "介绍一下", "搜", "查一下", "搜索"],
    },
    "calculator": {
        "func": calculator_tool,
        "desc": "数学计算，支持加减乘除和括号运算",
        "param": '{"expression": "数学表达式"}',
        "keywords": ["计算", "算", "等于", "乘", "除", "加", "减", "多少"],
    },
    "todo_add": {
        "func": lambda **kwargs: todo_manager.add(**kwargs),
        "desc": "添加待办事项，可指定优先级（高/中/低）",
        "param": '{"task": "任务内容", "priority": "高/中/低(可选)"}',
        "keywords": ["添加待办", "提醒我", "记一下", "别忘了"],
    },
    "todo_list": {
        "func": lambda: todo_manager.list_todos(),
        "desc": "查看所有待办事项列表",
        "param": "{} (无需参数)",
        "keywords": ["待办", "任务列表", "有什么事"],
    },
    "todo_complete": {
        "func": lambda **kwargs: todo_manager.complete(**kwargs),
        "desc": "标记待办事项为已完成",
        "param": '{"task_id": "待办ID数字"}',
        "keywords": ["完成", "做完了", "搞定了"],
    },
}


# =====================================================================
# 工具执行器
# =====================================================================

def execute_tool(tool_name, params):
    """
    统一的工具执行入口

    参数:
        tool_name: 工具名称，必须是 TOOLS 中的键
        params: 工具参数字典
    返回:
        工具执行结果字符串
    """
    if tool_name not in TOOLS:
        return f"[错误: 未知工具 '{tool_name}']"

    try:
        tool_func = TOOLS[tool_name]["func"]
        if isinstance(params, dict):
            return tool_func(**params)
        elif params is None or params == {}:
            return tool_func()
        else:
            return tool_func(params)
    except TypeError as e:
        return f"[参数错误: {e}]"
    except Exception as e:
        return f"[执行错误: {e}]"


def get_tools_description():
    """
    获取所有工具的描述文本（用于 Agent Prompt）

    返回:
        str: 格式化的工具列表
    """
    lines = []
    for name, info in TOOLS.items():
        lines.append(f"- {name}: {info['desc']} (参数: {info['param']})")
    return "\n".join(lines)


def get_tool_by_intent(intent):
    """
    根据意图获取对应的工具名列表

    参数:
        intent: 意图分类字符串
    返回:
        list: 工具名列表
    """
    intent_tool_map = {
        "天气查询": ["weather"],
        "知识搜索": ["search"],
        "数学计算": ["calculator"],
        "任务管理": ["todo_add", "todo_list", "todo_complete"],
    }
    return intent_tool_map.get(intent, [])
