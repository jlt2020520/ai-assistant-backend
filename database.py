"""
数据库模块

配置数据库连接池和会话管理，使用 SQLAlchemy + SQLite
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool
from models import Base

# 数据库连接配置
# 从环境变量读取数据库 URL，默认为本地 SQLite 文件
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./conversations.db')

# 创建数据库引擎
# 使用连接池优化性能，减少连接创建开销
engine = create_engine(
    DATABASE_URL,
    echo=False,              # 设为 True 可查看 SQL 语句（调试用）
    poolclass=QueuePool,     # 使用队列连接池
    pool_size=10,            # 常驻连接数
    max_overflow=20,         # 最大溢出连接数（超出常驻数后的额外连接）
    pool_pre_ping=True,      # 连接前健康检查，自动回收失效连接
    pool_recycle=3600,       # 连接回收时间（秒），防止连接超时
)

# 创建会话工厂
# autocommit=False: 需要手动调用 commit() 提交事务
# autoflush=False: 需要手动调用 flush() 刷新缓冲区
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    """
    初始化数据库，创建所有表结构
    
    根据 models.py 中定义的模型创建对应的数据库表
    如果表已存在，不会重复创建
    """
    Base.metadata.create_all(bind=engine)
    print("✅ 数据库初始化完成")

def get_db() -> Session:
    """
    获取数据库会话（生成器模式）
    
    用于 FastAPI 的 Depends 依赖注入
    确保会话正确关闭，避免连接泄漏
    
    Yields:
        Session: 数据库会话对象
    
    Example:
        @app.get('/api/items')
        def get_items(db: Session = Depends(get_db)):
            return db.query(Item).all()
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()