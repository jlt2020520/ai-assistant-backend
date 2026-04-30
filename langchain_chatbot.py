# langchain_chatbot.py
"""
LangChain 综合对话机器人
整合：基础对话 + 多轮记忆 + RAG知识库 + 命令系统
对比 Day 16：代码量减少 60%，功能更完善

学习目标：
- 综合运用 LangChain 各个组件
- 理解多轮记忆与 RAG 的结合使用
- 学习如何根据用户意图切换不同的处理模式

核心功能：
1. 普通对话：使用 SimpleMemory 保持上下文连贯
2. RAG问答：基于知识库回答政策相关问题
3. 智能判断：根据关键词自动选择使用哪种模式
4. 命令系统：支持 quit/reset/save/stats 等控制命令

架构设计：
- LangChainSmartBot: 主机器人类，协调各功能模块
- SimpleMemory: 对话历史管理（同任务3）
- _setup_rag(): 初始化知识库
- _create_rag_func(): 创建 RAG 回答函数
- chat(): 主对话逻辑，智能路由到不同模式

LangChain 1.x 说明：
- RetrievalQA 和 ConversationChain 已被移除
- 新趋势：显式组装组件，代码更清晰
- 优势：每个步骤透明可控，易于调试

安装依赖：
    pip install langchain langchain-community langchain-text-splitters docarray
"""

# ===== 导入依赖 =====
# 模型与消息
from langchain_community.chat_models import ChatZhipuAI  # 智谱 AI 聊天模型 (LangChain 0.2.x)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage  # 消息类型
from langchain_core.prompts import ChatPromptTemplate         # Prompt 模板

# 文档处理
from langchain_community.document_loaders import TextLoader   # 文本加载器
from langchain_text_splitters import RecursiveCharacterTextSplitter    # 递归文本分割器

# 向量化与检索
from langchain_community.embeddings import ZhipuAIEmbeddings  # 智谱嵌入模型 (LangChain 0.2.x)
from langchain_community.vectorstores import DocArrayInMemorySearch  # 内存向量库

# 工具库
from datetime import datetime    # 时间处理
import os                      # 环境变量
import json                    # JSON 序列化（保存对话）
from dotenv import load_dotenv  # 加载 .env 文件
from pathlib import Path        # 路径处理

# ===== 加载环境变量 =====
# 从 .env 文件读取 ZHIPU_API_KEY
load_dotenv()

class SimpleMemory:
  """
  简化的对话记忆管理类（同任务3）
  """

  def __init__(self):
    self.messages = []

  def add_user_message(self, content):
    self.messages.append(HumanMessage(content = content))

  def add_ai_message(self, content):
    self.messages.append(AIMessage(content = content))

  def get_messages(self):
    return self.messages

  def clear(self):
    self.messages = []

class LangChainSmartBot:
  """
  智能对话机器人（LangChain 1.x 版）
  
  功能模块：
  1. 普通对话：使用 SimpleMemory 保持多轮上下文
  2. RAG问答：基于向量知识库回答政策问题
  3. 智能路由：根据关键词自动切换模式
  
  设计要点：
  - RAG 回答不进入对话记忆（避免知识库内容污染日常对话）
  - 普通对话自动保存历史，支持上下文理解
  - 命令系统提供会话管理功能
  
  对比 Day 16：
  - Day 16: 200+ 行代码，手动管理所有逻辑
  - Day 17: 约 150 行代码，使用 LangChain 组件，更模块化
  """

  def __init__(self, model = 'chatglm_turbo'):
    """
    初始化机器人
    
    参数:
        model: 智谱 AI 模型名称，默认 'chatglm_turbo'
    """
    # ===== 初始化 LLM =====
    # ChatZhipuAI 是 LangChain 封装的智谱 AI 接口
    # temperature=0.7: 平衡创造性和确定性
    self.llm = ChatZhipuAI(
      api_key = os.getenv('ZHIPU_API_KEY'),
      model = model,
      temperature = 0.7
    )

    # ===== 构建 System Prompt =====
    # 包含当前时间信息，让 AI 知道"今天"是哪一天
    now = datetime.now()
    weekdays = ['一', '二', '三', '四', '五', '六', '日']
    current_time = f"{now.strftime('%Y年%m月%d日')} 星期{weekdays[now.weekday()]}"
    self.system_message = SystemMessage(
      content = f"""你是一个 helpful 的 AI 助手，今天是{current_time}。

回复格式要求：
- 使用 Markdown 格式
- 每个景点/要点单独一行，用换行分隔
- 使用 **粗体** 突出关键信息
- 适当使用列表和段落让内容更易读"""
    )

    # ===== 初始化记忆 =====
    # SimpleMemory 封装了对话历史管理
    self.memory = SimpleMemory()

    # ===== 初始化 RAG =====
    # rag_func 是创建的 RAG 回答函数
    # None 表示知识库加载失败，将回退到普通对话
    self.rag_func = None
    self._setup_rag()  # 加载知识库

    # ===== 会话统计 =====
    # 用于追踪会话时长、消息数量等
    self.session_start = datetime.now()
    self.message_count = 0

  def _setup_rag(self):
    """
    初始化知识库（如果不存在则创建示例）
    
    【2024-04-28 修改】支持多文件加载和智谱AI 64条限制处理
    
    修改内容：
    1. 原来只加载 company_policy.txt，现在加载目录下所有 .txt 和 .md 文件
    2. 原来使用 CharacterTextSplitter，现在改用 RecursiveCharacterTextSplitter 更智能分割
    3. 新增片段数限制（最多60个），避免超过智谱AI embedding API 的64条限制
    
    执行流程：
    1. 加载目录下所有 .txt/.md 文件（包括用户上传的）
    2. 如果没有支持的文件，创建示例 policy_file
    3. 使用递归分割器将文档分割成小块（chunk_size=500）
    4. 限制最多60个片段（智谱AI限制64条，留余量）
    5. 使用嵌入模型将文本转为向量
    6. 存储到向量数据库
    7. 创建 RAG 回答函数
    
    失败处理：
    - 如果知识库加载失败，rag_func 设为 None
    - 失败时打印警告，但不影响普通对话功能
    """
    # 使用当前文件所在目录作为基础路径
    current_dir = Path(__file__).parent
    # 【修改】使用 files 文件夹存放所有知识库文件
    files_dir = current_dir / "files"
    files_dir.mkdir(exist_ok=True)  # 如果目录不存在则创建
    
    policy_file = files_dir / "company_policy.txt"
    
    # ===== 创建示例政策文件 =====
    # 【修改】支持多格式文件：从 files 目录加载 .txt 和 .md 文件
    supported_patterns = ['*.txt', '*.md']
    all_files = []
    for pattern in supported_patterns:
      all_files.extend(files_dir.glob(pattern))
    
    # 【修改】如果没有找到任何支持的文件，才创建默认示例
    if not all_files:
      with open(policy_file, "w", encoding="utf-8") as f:
        f.write("""公司请假制度：
        1. 年假：入职满1年享有5天带薪年假
        2. 事假：需提前3天申请，无薪
        3. 病假：需提供医院证明，带薪80%
        4. 婚假：3天带薪

        公司报销政策：
        1. 差旅费：实报实销，需提供发票
        2. 交通费：公交地铁全额报销
        3. 餐饮费：出差期间每日限额200元
        """)
      all_files = [policy_file]

    try:
      # 加载所有支持的文件
      all_documents = []
      for file_path in all_files:
        loader = TextLoader(str(file_path), encoding='utf-8')
        docs = loader.load()
        all_documents.extend(docs)
        print(f"📄 加载文件: {file_path.name}")

      # 【修改】使用 RecursiveCharacterTextSplitter 替代 CharacterTextSplitter
      # 原因：RecursiveCharacterTextSplitter 会按优先级尝试多种分割符（段落->句子->词）
      # 这样能产生更合理的文本块，比固定长度的 CharacterTextSplitter 效果更好
      # chunk_size 从 200 增大到 500，减少总片段数，避免超过64条限制
      text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,      # 【修改】从 200 增大到 500，减少片段数量
        chunk_overlap = 50,
        separators=["\n\n", "\n", "。", "；", " ", ""]  # 按优先级分割
      )
      texts = text_splitter.split_documents(all_documents)
      
      # 【新增】限制最多60个片段，避免超过智谱AI embedding API 的64条限制
      # 智谱AI embed_documents 每次最多支持64条，超过会报错：
      # "input数组最大不得超过64条"
      if len(texts) > 60:
        print(f"⚠️ 片段数 {len(texts)} 超过60，只取前60个")
        texts = texts[:60]

      # 构建向量库
      # 【说明】现在片段数<=60，使用 from_documents 不会超过智谱AI 64条限制
      api_key = os.getenv('ZHIPU_API_KEY')
      if not api_key:
        raise ValueError("ZHIPU_API_KEY 环境变量未设置")
      embeddings = ZhipuAIEmbeddings(api_key=api_key)
      vectorstore = DocArrayInMemorySearch.from_documents(texts, embeddings)

      # 构建RAG链（手动组装，LangChain 1.x 方式）
      self.rag_func = self._create_rag_func(vectorstore)
      print(f"📚 知识库加载成功（共 {len(all_files)} 个文件，{len(texts)} 个片段）")
    except Exception as e:
      print(f"⚠️ 知识库加载失败: {e}")
      import traceback
      traceback.print_exc()
      self.rag_func = None

  def _create_rag_func(self, vectorstore):
    """
    创建 RAG 回答函数（手动组装组件）
    
    RAG 流程：
    1. 检索 (Retrieve): 从向量库找相关文档
    2. 增强 (Augment): 将文档作为上下文构建 Prompt
    3. 生成 (Generate): LLM 基于上下文生成回答
    
    参数:
        vectorstore: 向量数据库，存储了文档的向量表示
    
    返回:
        rag_invoke 函数: 输入问题和stream参数，返回答答
    """
    # 获取检索器，search_kwargs={'k': 2} 表示返回最相似的2个文档
    retriever = vectorstore.as_retriever(search_kwargs = {'k': 2})

    # 构建 Prompt 模板，包含 {context} 和 {question} 两个占位符
    prompt = ChatPromptTemplate.from_messages([
      ('system', '你是一个公司政策助手，基于以下参考文档回答问题：\n\n{context}'),
      ('human', '{question}')
    ])

    def format_docs(docs):
      """将检索到的文档格式化为带编号的字符串"""
      return "\n\n".join([f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs)])

    def rag_invoke(question, stream=False):
      """
      RAG 回答函数
      
      参数:
          question: 用户问题
          stream: 是否流式输出，默认False
      
      返回:
          stream=False: 返回完整字符串
          stream=True: 返回生成器，逐字 yield
      """
      # 步骤1: 检索相关文档
      docs = retriever.invoke(question)
      
      # 步骤2: 格式化上下文
      context = format_docs(docs)
      
      # 步骤3: 构建完整 Prompt
      messages = prompt.format_messages(context = context, question = question)
      
      if stream:
        # 流式输出：返回生成器，逐字 yield
        for chunk in self.llm.stream(messages):
          yield chunk.content
      else:
        # 普通输出：一次性返回完整回答
        response = self.llm.invoke(messages)
        return response.content

    return rag_invoke
  
  def _need_rag(self, user_input):
    """
    判断是否需要使用知识库
    
    【2024-04-28 修改】扩展关键词列表，支持通用文件查询
    
    修改内容：
    1. 原来只有公司政策关键词（请假、报销等）
    2. 现在新增通用文件查询关键词，支持上传的任意文档
    3. 新增关键词：文件、文档、总结、概括、根据、提到等
    
    触发条件：包含文件/文档相关关键词
    """
    keywords = [
      # 【原】公司政策关键词
      "公司", "政策", "请假", "报销", "年假", "病假", "制度",
      # 【新增】通用文件查询关键词，支持用户上传的任意文档
      "文件", "文档", "资料", "内容", "知识库",
      "总结", "概括", "介绍", "说明", "描述",
      "根据", "依据", "参考", "提到", "写道",
      "什么是", "有哪些", "怎么", "如何", "为什么"
    ]
    return any(kw in user_input for kw in keywords)

  def chat(self, user_input, stream=False):
    """
    主对话函数 - 智能路由到不同处理模式
    
    处理逻辑：
    1. 检测用户输入是否包含政策关键词
    2. 如果是政策问题且知识库可用 → 使用 RAG 模式
    3. 否则 → 使用普通对话模式
    
    模式说明：
    - RAG 模式：不保存到记忆，避免知识库内容污染日常对话
    - 普通模式：自动保存到记忆，支持上下文连贯
    
    参数:
        user_input: 用户输入的文本
        stream: 是否使用流式输出（打字机效果），默认False
    
    返回:
        AI 的回答文本
    """
    self.message_count += 1

    # ===== 判断是否需要 RAG =====
    # 检查用户问题是否包含政策关键词
    # 且知识库是否成功加载（rag_func 不为 None）
    if self._need_rag(user_input) and self.rag_func:
      # ===== RAG 模式 =====
      # 基于知识库回答，不进入对话记忆
      # 原因：知识库内容是客观政策，不需要记住
      if stream:
        print("🤖 AI [知识库]: ", end="", flush=True)
        result = self.rag_func(user_input, stream=True)
        return f"[知识库] {result}"
      else:
        result = self.rag_func(user_input, stream=False)
        return f"[知识库] {result}"

    else:
      # ===== 普通对话模式 =====
      # 1. 添加用户消息到记忆
      self.memory.add_user_message(user_input)
      
      # 2. 构建完整消息列表（System + History + 当前消息）
      messages = [self.system_message] + self.memory.get_messages()
      
      if stream:
        # 流式输出：逐字显示，打字机效果
        full_response = ""
        print("🤖 AI: ", end="", flush=True)
        for chunk in self.llm.stream(messages):
          content = chunk.content
          print(content, end="", flush=True)
          full_response += content
        print()  # 最后换行
        # 3. 添加 AI 回复到记忆（保存完整内容）
        self.memory.add_ai_message(full_response)
        return full_response
      else:
        # 普通输出：一次性返回完整回答
        # 3. 调用 LLM 生成回答
        response = self.llm.invoke(messages)
        
        # 4. 添加 AI 回复到记忆
        self.memory.add_ai_message(response.content)
        
        return response.content

  def chat_stream(self, user_input):
    """
    流式对话生成器 - 逐字返回 AI 回复（支持 RAG）
    
    用于 SSE (Server-Sent Events) 流式输出到前端
    
    参数:
        user_input: 用户输入的文本
    
    返回:
        生成器，每次 yield 一个字符或片段
    """
    self.message_count += 1

    # 判断是否需要使用知识库
    if self._need_rag(user_input) and self.rag_func:
      # ===== RAG 流式模式 =====
      # 基于知识库回答，不进入对话记忆
      yield "[知识库] "
      
      # 调用 RAG 函数进行流式输出
      full_response = "[知识库] "
      for chunk in self.rag_func(user_input, stream=True):
        full_response += chunk
        yield chunk
        
    else:
      # ===== 普通对话流式模式 =====
      # 添加用户消息到记忆
      self.memory.add_user_message(user_input)
      messages = [self.system_message] + self.memory.get_messages()

      # 流式输出：逐字返回
      full_response = ""
      for chunk in self.llm.stream(messages):
        content = chunk.content
        full_response += content
        yield content

      # 保存完整回复到记忆
      self.memory.add_ai_message(full_response)

  def reset_conversation(self):
    """
    清空对话历史，用于开始新的对话会话
    """
    self.memory.clear()
    self.message_count = 0
    self.session_start = datetime.now()
    return '对话历史已清空'

  def save_conversation(self, filename = None):
    """
    保存对话历史到 JSON 文件
    
    参数:
        filename: 保存文件名，默认自动生成（带时间戳）
    
    返回:
        保存成功的提示信息
    """
    # 自动生成文件名：langchain_chat_年月日_时分秒.json
    if filename is None:
      filename = f"langchain_chat_{self.session_start.strftime('%Y%m%d_%H%M%S')}.json"
    
    # 将消息对象转为可序列化的字典列表
    messages = self.memory.get_messages()
    data = {
      'session_start': self.session_start.isoformat(),
      'message_count': self.message_count,
      'memory': [{'role': type(m).__name__, 'content': m.content} for m in messages]
    }

    # 写入 JSON 文件
    with open(filename, 'w', encoding = 'utf-8') as f:
      json.dump(data, f, ensure_ascii=False, indent = 2)

    return f"对话已保存到：{filename}"

  def show_stats(self):
    """
    显示会话统计信息
    
    返回:
        包含会话时长、消息数量、记忆长度的字典
    """
    duration = datetime.now() - self.session_start
    return {
      "duration_minutes": duration.seconds // 60,
      "message_count": self.message_count,
      "memory_length": len(self.memory.get_messages())
    }


def run_chatbot():
  """
  运行对话机器人的主循环
  
  流程：
  1. 打印欢迎信息和命令说明
  2. 初始化机器人（加载知识库）
  3. 进入交互循环，等待用户输入
  4. 根据输入类型（命令或对话）执行相应操作
  
  支持的命令：
  - quit: 退出程序，显示会话统计
  - reset: 清空对话记忆
  - save: 保存对话历史到文件
  - stats: 显示当前会话统计
  - stream: 切换流式输出模式
  """
  # ===== 欢迎信息 =====
  print("=" * 50)
  print("🤖 LangChain 智能对话机器人")
  print("=" * 50)
  print("功能：普通对话 | RAG知识库 | 多轮记忆 | 流式输出")
  print("命令：")
  print("  quit   - 退出")
  print("  reset  - 清空记忆")
  print("  save   - 保存对话")
  print("  stats  - 显示统计")
  print("  stream - 切换流式输出模式")
  print("=" * 50)

  # ===== 初始化机器人 =====
  # 此时会加载知识库，如果失败会打印警告
  bot = LangChainSmartBot()
  
  # 流式输出模式开关
  stream_mode = False

  # ===== 交互主循环 =====
  while True:
    # 获取用户输入
    user_input = input("\n👤 你: ").strip()

    # 忽略空输入
    if not user_input:
      continue
    
    # ===== 命令处理 =====
    if user_input.lower() == 'quit':
      # 退出命令：显示统计并结束
      stats = bot.show_stats()
      print(f"\n📊 会话统计: {stats}")
      print("👋 再见！")
      break
      
    elif user_input.lower() == 'reset':
      # 重置命令：清空记忆
      result = bot.reset_conversation()
      print(f"🔄 {result}")
      continue
      
    elif user_input.lower() == 'save':
      # 保存命令：导出对话历史
      result = bot.save_conversation()
      print(f"💾 {result}")
      continue
      
    elif user_input.lower() == 'stats':
      # 统计命令：显示当前状态
      stats = bot.show_stats()
      print(f"📊 {stats}")
      continue

    elif user_input.lower() == 'stream':
      # 流式输出命令：切换模式
      stream_mode = not stream_mode
      print(f"🔄 流式输出模式：{stream_mode}")
      continue

    # ===== 对话处理 =====
    # 非命令输入，交由 chat 方法处理
    # 根据 stream_mode 决定是否使用流式输出
    if stream_mode:
      response = bot.chat(user_input, stream=True)
      # 流式输出已经在 chat 方法中打印，这里不需要再打印
    else:
      response = bot.chat(user_input, stream=False)
      print(f"🤖 AI: {response}")


# ===== 程序入口 =====
if __name__ == '__main__':
  run_chatbot()
  
# ===== 扩展学习 =====
# 1. 尝试修改 company_policy.txt 添加新政策，看 RAG 如何回答
# 2. 调整 _need_rag() 中的 keywords，改变触发 RAG 的条件
# 3. 添加更多命令，如 'memory' 查看当前记忆内容
# 4. 将聊天记录保存为 Markdown 格式，更易阅读
# 5. 尝试用不同的 Prompt 模板改变 AI 的回答风格
