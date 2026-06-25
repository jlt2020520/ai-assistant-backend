"""
数据模型模块

定义对话相关的数据库表结构，使用 SQLAlchemy ORM
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Index
from sqlalchemy.ext.declarative import declarative_base

# 基础类，所有模型都继承此类
Base = declarative_base()


class Conversation(Base):
    """
    对话消息模型

    存储用户和 AI 之间的所有对话消息

    Attributes:
        id (int): 自增主键
        session_id (str): 会话唯一标识，用于关联同一对话的多个消息
        role (str): 消息发送者角色，'user' 表示用户，'ai' 表示 AI
        content (str): 消息内容文本
        created_at (datetime): 消息创建时间
    """
    __tablename__ = 'conversations'  # 数据库表名

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True,
                        nullable=False)  # 会话ID，用于查询同一对话
    role = Column(String(10), nullable=False)  # 'user' 或 'ai'
    content = Column(Text, nullable=False)  # 消息内容
    created_at = Column(DateTime, default=datetime.utcnow, index=True)  # 创建时间

    # 复合索引：优化按会话ID和时间排序的查询（对话历史）
    __table_args__ = (
        Index('idx_session_created', 'session_id', 'created_at'),
    )

    def to_dict(self):
        """
        将模型转换为字典格式，用于 API 响应

        Returns:
            dict: 包含消息数据的字典
        """
        return {
            'id': self.id,
            'session_id': self.session_id,
            'role': self.role,
            'content': self.content,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class UserPreference(Base):
    """
    用户偏好模型

    持久化存储用户的长期偏好信息（如姓名、喜好等），
    跨会话保留，支持 Agent 的长期记忆功能。
    """
    __tablename__ = 'user_preferences'

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True, nullable=False)
    key = Column(String(50), nullable=False)
    value = Column(String(500), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index('idx_pref_session_key', 'session_id', 'key', unique=True),
    )

    def to_dict(self):
        """将模型转换为字典格式"""
        return {
            'id': self.id,
            'session_id': self.session_id,
            'key': self.key,
            'value': self.value,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
