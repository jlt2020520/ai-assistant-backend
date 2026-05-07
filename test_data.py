# test_data.py - 生成100条测试消息
from database import SessionLocal
from models import Conversation
import uuid

def generate_test_data():
    session_id = "test-session-001"
    db = SessionLocal()
    
    # 清理旧数据
    db.query(Conversation).filter(Conversation.session_id == session_id).delete()
    
    # 生成100条交替消息
    for i in range(50):
        # 用户消息
        user_msg = Conversation(
            session_id=session_id,
            role="user",
            content=f"这是第{i+1}条测试消息，用于验证虚拟滚动性能。" * 5
        )
        db.add(user_msg)
        
        # AI消息
        ai_msg = Conversation(
            session_id=session_id,
            role="ai",
            content=f"【AI回复】收到您的第{i+1}条消息，虚拟滚动测试数据生成中..." * 8
        )
        db.add(ai_msg)
    
    db.commit()
    db.close()
    print(f"✅ 已生成100条测试消息")

if __name__ == "__main__":
    generate_test_data()