"""
AI 助手 API - FastAPI 后端服务

运行方式：
1. 本地开发：uvicorn main:app --reload --port 8000
2. 生产环境：uvicorn main:app --host 0.0.0.0 --port 8000
"""

# ========== 1. 标准库导入 ==========
import os              # 操作系统接口，用于读取环境变量
import uuid            # 生成唯一标识符，用于会话ID
import json            # JSON 数据处理，用于 SSE 流式响应
import asyncio         # 异步编程支持
import shutil          # 文件操作工具
from datetime import datetime    # 日期时间处理
from pathlib import Path         # 面向对象的文件路径操作
from contextlib import asynccontextmanager  # 异步上下文管理器
from typing import List, Optional           # 类型提示支持

# ========== 2. 第三方库导入 ==========
from dotenv import load_dotenv  # 加载 .env 环境变量文件
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks  # FastAPI 核心组件
from fastapi.middleware.cors import CORSMiddleware      # 跨域资源共享中间件
from fastapi.middleware.gzip import GZipMiddleware      # GZip 压缩中间件
from fastapi.responses import StreamingResponse         # 流式响应支持（SSE）
from pydantic import BaseModel    # 数据模型验证
from sqlalchemy.orm import Session  # 数据库会话

# 缓存
import redis                                            # Redis 客户端
from fastapi_cache import FastAPICache                  # FastAPI 缓存框架
from fastapi_cache.backends.redis import RedisBackend   # Redis 缓存后端
from fastapi_cache.decorator import cache               # 缓存装饰器

# ========== 3. 本地模块导入 ==========
from database import init_db, get_db, SessionLocal       # 数据库初始化、会话获取
from models import Conversation, UserPreference        # 对话数据模型 + 用户偏好模型
from middlewares import PerformanceMiddleware            # 性能监控中间件
from langchain_chatbot import LangChainSmartBot          # AI Agent 核心类
from tools import TOOLS, get_tools_description          # Agent 工具定义

# 加载环境变量（从 .env 文件读取配置）
load_dotenv()

# ========== 4. 应用生命周期管理 ==========


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器

    启动时：
    - 初始化数据库表结构
    - 连接 Redis 缓存

    关闭时：
    - 清理资源
    """
    # ===== 启动时初始化 =====
    init_db()  # 创建数据库表

    # 初始化 Redis 缓存（如果没有 Redis，会自动降级为内存缓存）
    try:
        redis_client = redis.from_url(
            # 从环境变量读取 Redis 地址
            os.getenv('REDIS_URL', 'redis://localhost:6379'),
            encoding='utf8',
            decode_responses=True
        )
        FastAPICache.init(RedisBackend(redis_client), prefix="ai-chat")
        print("✅ Redis 缓存已启用")
    except Exception:
        # Redis 连接失败时，应用仍可正常运行，只是缓存功能不可用
        print("⚠️ Redis not available, cache disabled")

    yield  # 应用运行期间

    # ===== 关闭时清理 =====
    print("应用关闭")

# ========== 5. 创建 FastAPI 应用实例 ==========
app = FastAPI(
    title="AI Agent 助手 API",    # API 文档标题
    version="3.0.0",             # API 版本号（升级为 Agent 架构）
    lifespan=lifespan             # 生命周期管理器
)

# ========== 6. 注册中间件 ==========
# 性能监控中间件 - 记录请求处理时间，标记慢请求
app.add_middleware(PerformanceMiddleware)

# 缓存键生成函数


def get_conversation_cache_key(session_id: str, limit: int = 50) -> str:
    """生成对话历史的缓存键"""
    return f"conversations:{session_id}:{limit}"

# 清除对话历史缓存


async def clear_conversation_cache(session_id: str):
    """当对话更新时清除缓存"""
    try:
        # 清除该会话的所有常见 limit 值的缓存
        for limit in [10, 20, 50, 100]:
            cache_key = get_conversation_cache_key(session_id, limit)
            await FastAPICache.get_backend().clear(cache_key)
        print(f"✅ 已清除会话 {session_id} 的缓存")
    except Exception as e:
        print(f"⚠️ 清除缓存失败: {e}")

# GZip 压缩中间件 - 对大于 1000 字节的响应进行压缩，减少传输体积
app.add_middleware(GZipMiddleware, minimum_size=1000)

# CORS 跨域中间件 - 允许前端跨域访问 API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        'http://localhost:5173',                      # 本地开发服务器
        'https://lucent-mousse-b62a42.netlify.app',   # Netlify 部署地址
        'https://*.netlify.app'                       # 所有 Netlify 子域名
    ],
    allow_credentials=True,    # 允许携带 Cookie
    allow_methods=['*'],       # 允许所有 HTTP 方法
    allow_headers=['*']        # 允许所有请求头
)

# ========== 7. 全局实例 ==========
# AI Agent 单例 - 负责处理所有对话逻辑，包括意图路由、工具调用、RAG检索
bot = LangChainSmartBot()

# ========== 8. 请求数据模型 ==========


class ChatRequest(BaseModel):
    """聊天请求模型"""
    message: str                      # 用户输入的消息内容
    session_id: Optional[str] = None  # 会话ID（可选，用于关联对话历史）
    stream: bool = True                # 是否使用流式响应（打字机效果）


class MessageSaveRequest(BaseModel):
    """消息保存请求模型"""
    role: str       # 消息角色：'user' 或 'ai'
    content: str    # 消息内容

# 生成或获取session_id


def get_or_create_session_id(session_id: Optional[str] = None) -> str:
    return session_id or str(uuid.uuid4())

# ========== 9. 工具函数 ==========


def generate_session_id():
    """
    生成新的会话ID

    Returns:
        str: UUID 格式的唯一标识符
    """
    return str(uuid.uuid4())


@app.get('/api/conversations/{session_id}')
@cache(expire=30)  # 缓存 30 秒
async def get_conversation_history(
    session_id: str,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """获取对话历史（带缓存）"""
    try:
        messages = db.query(Conversation).filter(
            Conversation.session_id == session_id
        ).order_by(Conversation.created_at.desc()).limit(limit).all()

        # 反转顺序，按时间正序返回
        return {
            "session_id": session_id,
            "total": len(messages),
            "messages": [msg.to_dict() for msg in reversed(messages)]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")


@app.post('/api/conversations/{session_id}/save')
async def save_message(
    session_id: str,
    request: MessageSaveRequest,
    db: Session = Depends(get_db)
):
    """保存单条信息并清除缓存"""
    try:
        msg = Conversation(
            session_id=session_id,
            role=request.role,
            content=request.content
        )
        db.add(msg)
        db.commit()
        db.refresh(msg)

        # 清除该会话的缓存
        await clear_conversation_cache(session_id)

        return {
            "status": 'saved',
            "id": msg.id,
            "created_at": msg.created_at.isoformat()
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"保存失败: {str(e)}")


@app.delete('/api/conversations/{session_id}')
async def clear_conversation(session_id: str, db: Session = Depends(get_db)):
    """清空历史对话并清除缓存"""
    try:
        deleted = db.query(Conversation).filter(
            Conversation.session_id == session_id).delete()
        db.commit()

        # 清除该会话的缓存
        await clear_conversation_cache(session_id)

        return {
            "status": "cleared",
            "deleted_count": deleted
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"清空失败: {str(e)}")


@app.post('/api/chat')
async def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    """
    主要聊天接口 - 处理用户消息并返回 AI 回复

    支持两种模式：
    1. 流式响应（stream=true）：使用 SSE 实时返回打字机效果
    2. 普通响应（stream=false）：一次性返回完整回复

    Args:
        request: 包含 message, session_id, stream 的聊天请求
        background_tasks: FastAPI 后台任务，用于异步保存消息

    Returns:
        StreamingResponse（流式）或 {"response": "...", "session_id": "..."}（普通）
    """
    session_id = get_or_create_session_id(request.session_id)

    # 保存用户消息
    def save_user_message():
        db = SessionLocal()
        try:
            msg = Conversation(
                session_id=session_id,
                role='user',
                content=request.message
            )
            db.add(msg)
            db.commit()
        finally:
            db.close()

    # 后台保存用户消息
    background_tasks.add_task(save_user_message)

    if request.stream:
        # 流式响应：使用生成器
        async def generate():
            full_response = ""
            mode = ""
            tool_calls_data = []
            for event in bot.chat_stream(request.message):
                event_type = event.get("type", "text")
                event_content = event.get("content", "")

                if event_type == "mode":
                    # 模式标签（工具调用/知识库/对话）
                    mode = event_content
                    yield f"data: {json.dumps({'mode': mode})}\n\n"
                elif event_type == "tool_call":
                    # 工具调用详情
                    tool_calls_data = event_content
                    yield f"data: {json.dumps({'tool_calls': event_content})}\n\n"
                elif event_type == "text":
                    # 文本内容
                    full_response += event_content
                    yield f"data: {json.dumps({'text': event_content})}\n\n"
                    await asyncio.sleep(0.01)
                elif event_type == "done":
                    pass

            # 流结束后保存AI回复
            def save_ai_message():
                db = SessionLocal()
                try:
                    msg = Conversation(
                        session_id=session_id,
                        role='ai',
                        content=full_response
                    )
                    db.add(msg)
                    db.commit()
                finally:
                    db.close()

            # 同步用户偏好到数据库
            def sync_preferences():
                db = SessionLocal()
                try:
                    prefs = bot.get_preferences()
                    for key, value in prefs.items():
                        existing = db.query(UserPreference).filter(
                            UserPreference.session_id == session_id,
                            UserPreference.key == key
                        ).first()
                        if existing:
                            existing.value = value
                        else:
                            db.add(UserPreference(
                                session_id=session_id,
                                key=key,
                                value=value
                            ))
                    db.commit()
                finally:
                    db.close()

            background_tasks.add_task(save_ai_message)
            background_tasks.add_task(sync_preferences)
            yield f"data: {json.dumps({'done': True, 'mode': mode, 'tool_calls': tool_calls_data})}\n\n"
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
                "Connection": "keep-alive"
            }
        )
    else:
        result = bot.chat(request.message)
        answer = result["answer"]
        mode = result.get("mode", "对话")
        tool_calls = result.get("tool_calls", [])

        # 保存 AI 回复
        def save_ai_message():
            db = SessionLocal()
            try:
                msg = Conversation(
                    session_id=session_id,
                    role='ai',
                    content=answer
                )
                db.add(msg)
                db.commit()
            finally:
                db.close()

        # 同步用户偏好到数据库
        def sync_preferences():
            db = SessionLocal()
            try:
                prefs = bot.get_preferences()
                for key, value in prefs.items():
                    existing = db.query(UserPreference).filter(
                        UserPreference.session_id == session_id,
                        UserPreference.key == key
                    ).first()
                    if existing:
                        existing.value = value
                    else:
                        db.add(UserPreference(
                            session_id=session_id,
                            key=key,
                            value=value
                        ))
                db.commit()
            finally:
                db.close()

        background_tasks.add_task(save_ai_message)
        background_tasks.add_task(sync_preferences)
        return {
            'response': answer,
            'session_id': session_id,
            'mode': mode,
            'tool_calls': tool_calls
        }

# 获取或创建session_id的辅助接口
# ----- 会话管理 -----


@app.get('/api/session')
async def get_session():
    """
    获取新的会话ID

    用于初始化新的对话会话

    Returns:
        {"session_id": "uuid-string"}
    """
    return {"session_id": str(uuid.uuid4())}


@app.post('/api/reset')
async def reset():
    """
    重置 AI 对话上下文（清短期记忆，保留长期偏好）

    Returns:
        {"message": "已重置（偏好已保留）"}
    """
    bot.reset_conversation()
    return {"message": "已重置（偏好已保留）"}

# ----- 文件管理 -----


@app.post('/api/upload')
async def upload_file(file: UploadFile = File(...)):
    """
    上传文件并重建知识库（RAG）

    支持格式：.txt, .md, .pdf, .docx
    上传后会自动：
    1. 保存文件到服务器
    2. 分割文档为片段
    3. 生成向量嵌入
    4. 更新向量索引

    Args:
        file: 上传的文件对象

    Returns:
        {"data": {"message": "...", "filename": "..."}} 或 {"error": "..."}
    """
    try:
        # 【修改】保存到 files 目录
        upload_dir = Path(__file__).parent / "files"
        upload_dir.mkdir(exist_ok=True)  # 确保目录存在
        file_path = upload_dir / file.filename

        # 保存文件
        with open(file_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)

        # 重新初始化 RAG（加载新知识库）
        bot._setup_rag()

        return {
            "data": {
                "message": f"文件 '{file.filename}' 上传成功，知识库已更新",
                "filename": file.filename
            }
        }
    except Exception as e:
        return {"error": f"上传失败: {str(e)}"}


@app.get('/api/files')
async def list_files():
    """
    列出所有已上传的知识库文件

    Returns:
        {"data": {"files": ["file1.txt", "file2.md", ...]}} 或 {"error": "..."}
    """
    try:
        # 【修改】从 files 目录读取
        upload_dir = Path(__file__).parent / "files"
        upload_dir.mkdir(exist_ok=True)  # 确保目录存在
        files = [f.name for f in upload_dir.iterdir()
                 if f.suffix.lower() in ['.txt', '.md', '.pdf', '.docx']]
        return {
            "data": {"files": files}
        }
    except Exception as e:
        return {"error": str(e)}


# ======================================================================
# Agent 相关 API（新增）
# ======================================================================

@app.get('/api/tools')
async def list_tools():
    """
    列出所有可用的 Agent 工具

    Returns:
        {"tools": [{"name": "...", "desc": "...", "param": "..."}, ...]}
    """
    tools_list = []
    for name, info in TOOLS.items():
        tools_list.append({
            "name": name,
            "desc": info["desc"],
            "param": info["param"]
        })
    return {"tools": tools_list}


class ToolExecuteRequest(BaseModel):
    """工具执行请求模型"""
    tool_name: str
    params: dict = {}


@app.post('/api/tools/execute')
async def execute_tool_api(request: ToolExecuteRequest):
    """
    直接执行指定工具（调试用）

    Args:
        request: 包含 tool_name 和 params 的请求
    Returns:
        {"tool": "...", "params": {...}, "result": "..."}
    """
    from tools import execute_tool
    result = execute_tool(request.tool_name, request.params)
    return {
        "tool": request.tool_name,
        "params": request.params,
        "result": result
    }


@app.get('/api/preferences/{session_id}')
async def get_preferences(session_id: str, db: Session = Depends(get_db)):
    """
    获取用户偏好

    Returns:
        {"session_id": "...", "preferences": [{"key": "...", "value": "..."}, ...]}
    """
    # 优先从内存中获取
    memory_prefs = bot.get_preferences()
    if memory_prefs:
        return {
            "session_id": session_id,
            "preferences": [{"key": k, "value": v} for k, v in memory_prefs.items()]
        }

    # 内存无数据时从数据库获取
    prefs = db.query(UserPreference).filter(
        UserPreference.session_id == session_id
    ).all()
    return {
        "session_id": session_id,
        "preferences": [p.to_dict() for p in prefs]
    }


@app.delete('/api/preferences/{session_id}')
async def clear_preferences(session_id: str, db: Session = Depends(get_db)):
    """
    清除用户偏好

    Returns:
        {"status": "cleared", "deleted_count": N}
    """
    bot.clear_all()
    deleted = db.query(UserPreference).filter(
        UserPreference.session_id == session_id
    ).delete()
    db.commit()
    return {"status": "cleared", "deleted_count": deleted}


@app.get('/api/stats')
async def get_stats():
    """
    获取 Agent 会话统计

    Returns:
        {"message_count": N, "memory_length": N, "long_term_facts": N, ...}
    """
    return bot.show_stats()

# 测试接口


@app.get("/")
async def root():
    return {"message": "AI Assistant Backend is running!", "status": "healthy"}

# ========== 11. 应用入口 ==========
if __name__ == "__main__":
    import uvicorn
    # 使用 uvicorn 运行应用
    # 生产环境应使用 0.0.0.0 监听所有网络接口
    # 开发环境可使用 --reload 开启热重载
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
