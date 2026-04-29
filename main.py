# main.py
# 
# 运行方式：
# 1. 本地开发（热重载）：
#    .\venv\Scripts\python -m uvicorn main:app --reload --port 8000
#
# 2. 生产环境：
#    .\venv\Scripts\python -m uvicorn main:app --host 0.0.0.0 --port 8000
#
# 3. Railway/Render 等平台使用 Procfile：
#    web: uvicorn main:app --host 0.0.0.0 --port $PORT
#
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pathlib import Path
from dotenv import load_dotenv
import shutil
import os

# 加载本地环境变量
load_dotenv()

# 从本地导入（不再依赖 days_17）
from langchain_chatbot import LangChainSmartBot

app = FastAPI()

# CORS - 允许 Vue访问
app.add_middleware(
  CORSMiddleware,
  allow_origins = [
    'http://localhost:5173',  # 本地开发
    'https://lucent-mousse-b62a42.netlify.app',  # Netlify 部署
    'https://*.netlify.app'  # 所有 Netlify 子域名
  ],
  allow_methods = ['*'],
  allow_headers = ['*']
)

# 全局 bot 实例
bot = LangChainSmartBot()

import asyncio

@app.post('/api/chat')
async def chat(message: str, stream: bool = False):
    if stream:
        # 流式响应：使用生成器
        async def generate():
            for chunk in bot.chat_stream(message):
                yield f"data: {chunk}\n\n"
                await asyncio.sleep(0.01)  # 让出控制权，确保立即发送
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
        # 普通响应
        response = bot.chat(message, stream=False)
        return { 'response': response }

@app.post('/api/reset')
async def reset():
    bot.reset_conversation()
    return {"message": "已重置"}

@app.post('/api/upload')
async def upload_file(file: UploadFile = File(...)):
    """
    上传文件并重建知识库
    
    支持 .txt, .md, .pdf 等文本文件
    上传后会自动分割、嵌入并更新向量索引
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
    """列出已上传的知识库文件"""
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


if __name__ == "__main__":
    import uvicorn
    # 生产环境使用 0.0.0.0
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))