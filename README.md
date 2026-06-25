# 🤖 AI 智能助手

[![Deploy Status](https://img.shields.io/badge/deploy-netlify-success)](你的链接)
[![Python](https://img.shields.io/badge/python-3.11-blue)]()
[![Vue](https://img.shields.io/badge/vue-3.4-green)]()

> 一个基于 RAG 技术的全栈 AI 聊天应用，支持知识库文档问答、流式响应和语音输入

## ✨ 核心特性

- **RAG 检索增强** - 基于上传文档的智能问答
- **流式打字机效果** - 实时逐字显示 AI 回复
- **虚拟滚动优化** - 万条消息不卡顿
- **语音输入** - 支持 Web Speech API
- **多格式导出** - Markdown/JSON/TXT
- **对话历史持久化** - SQLite + Redis 缓存

## 🚀 在线演示

**前端**: https://lucent-mousse-b62a42.netlify.app
**后端 API**: https://web-production-b3724.up.railway.app

## 🛠️ 技术栈

### 后端
- FastAPI + Uvicorn
- LangChain + OpenAI API
- ChromaDB 向量数据库
- SQLAlchemy + SQLite
- Redis 缓存
- GZip 压缩

### 前端
- Vue 3 + Vite
- vue-virtual-scroller
- marked (Markdown渲染)
- Web Speech API

## 📦 快速开始

### 后端部署
```bash
cd ai-assistant-backend
python -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload

# deactivate  退出.venv虚拟环境
```

### 前端部署
```bash
cd ai-assistant-frontend
npm install
npm run dev
```

## 📸 功能截图

![alt text](image.png)