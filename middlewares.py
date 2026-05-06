"""
中间件模块

提供 HTTP 中间件，用于请求处理和性能监控
"""

import time
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

class PerformanceMiddleware(BaseHTTPMiddleware):
    """
    性能监控中间件
    
    记录每个请求的处理时间，识别慢请求（超过 1 秒）
    并在响应头中添加处理时间信息，便于性能分析
    
    Attributes:
        继承自 BaseHTTPMiddleware，会自动注册到 FastAPI 应用
    
    Example:
        app.add_middleware(PerformanceMiddleware)
    """
    
    async def dispatch(self, request: Request, call_next):
        """
        处理请求并记录性能指标
        
        Args:
            request (Request): FastAPI 请求对象
            call_next (Callable): 调用下一个中间件或路由处理函数
        
        Returns:
            Response: HTTP 响应对象（添加了 X-Process-Time 头）
        """
        # 记录请求开始时间
        start_time = time.time()
        
        # 调用下一个中间件或路由处理
        response = await call_next(request)
        
        # 计算处理耗时
        process_time = time.time() - start_time
        
        # 记录慢请求（超过 1 秒），用于性能告警
        if process_time > 1.0:
            print(f"⚠️ 慢请求: {request.method} {request.url.path} - {process_time:.2f}s")
        
        # 在响应头中添加处理时间，便于前端监控
        response.headers["X-Process-Time"] = str(process_time)
        
        return response