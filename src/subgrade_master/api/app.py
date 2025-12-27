"""
FastAPI应用主模块
=================

本模块定义FastAPI应用实例和中间件配置。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from loguru import logger

from subgrade_master.api.routes import (
    project_router, soil_router, monitoring_router,
    warning_router, analysis_router, system_router
)
from subgrade_master.database import init_db, get_db
from subgrade_master.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """
    应用生命周期管理

    启动时初始化数据库，关闭时清理资源。
    """
    # 启动
    settings = get_settings()
    logger.info("SubgradeMaster API 正在启动...")

    # 初始化数据库
    init_db(
        url=settings.database.connection_string,
        echo=settings.database.echo,
        create_tables=True
    )
    logger.info("数据库已初始化")

    yield

    # 关闭
    logger.info("SubgradeMaster API 正在关闭...")
    get_db().close()
    logger.info("数据库连接已关闭")


def create_app() -> FastAPI:
    """
    创建FastAPI应用实例

    返回:
        FastAPI: 应用实例
    """
    settings = get_settings()

    app = FastAPI(
        title="SubgradeMaster API",
        description="""
# SubgradeMaster 路基工程全生命周期管理系统

本系统提供路基工程的完整解决方案，包括：

## 功能模块

- **土工试验分析**: 土样管理、物理力学性质分析、土体分类
- **荷载计算**: Boussinesq应力计算、荷载组合
- **沉降预测**: 多种预测方法、实时预测
- **施工监测**: 实时数据采集、趋势分析、异常检测
- **风险预警**: 多维度评估、自动预警、通知推送

## 技术特点

- 高性能数值计算（支持GPU加速）
- 实时数据处理
- 完整的RESTful API
- 符合中国工程规范

## API版本

当前版本: v1.0.0
        """,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan
    )

    # 配置CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    api_prefix = "/api/v1"
    app.include_router(project_router, prefix=api_prefix)
    app.include_router(soil_router, prefix=api_prefix)
    app.include_router(monitoring_router, prefix=api_prefix)
    app.include_router(warning_router, prefix=api_prefix)
    app.include_router(analysis_router, prefix=api_prefix)
    app.include_router(system_router, prefix=api_prefix)

    # 注册异常处理器
    register_exception_handlers(app)

    # 注册中间件
    register_middlewares(app)

    return app


def register_exception_handlers(app: FastAPI) -> None:
    """注册异常处理器"""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """请求验证错误处理"""
        errors = []
        for error in exc.errors():
            errors.append({
                "loc": error["loc"],
                "msg": error["msg"],
                "type": error["type"]
            })

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "success": False,
                "error_code": "VALIDATION_ERROR",
                "message": "请求数据验证失败",
                "details": {"errors": errors}
            }
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """通用异常处理"""
        logger.exception(f"未处理的异常: {exc}")

        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error_code": "INTERNAL_ERROR",
                "message": "服务器内部错误",
                "details": {"error": str(exc)}
            }
        )


def register_middlewares(app: FastAPI) -> None:
    """注册中间件"""

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """请求日志中间件"""
        start_time = datetime.now()

        response = await call_next(request)

        process_time = (datetime.now() - start_time).total_seconds() * 1000

        logger.info(
            f"{request.method} {request.url.path} "
            f"- {response.status_code} "
            f"- {process_time:.2f}ms"
        )

        response.headers["X-Process-Time"] = f"{process_time:.2f}ms"
        return response

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        """安全头中间件"""
        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"

        return response


# 创建应用实例
app = create_app()


@app.get("/", tags=["根路径"])
async def root():
    """
    API根路径

    返回API基本信息。
    """
    return {
        "name": "SubgradeMaster API",
        "version": "1.0.0",
        "description": "路基工程全生命周期管理系统",
        "docs_url": "/docs",
        "health_url": "/api/v1/system/health"
    }


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
    workers: int = 1
) -> None:
    """
    运行API服务器

    参数:
        host: 主机地址
        port: 端口号
        reload: 是否启用热重载
        workers: 工作进程数
    """
    import uvicorn

    logger.info(f"启动 SubgradeMaster API 服务器: http://{host}:{port}")

    uvicorn.run(
        "subgrade_master.api.app:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers,
        log_level="info"
    )


if __name__ == "__main__":
    run_server(reload=True)
