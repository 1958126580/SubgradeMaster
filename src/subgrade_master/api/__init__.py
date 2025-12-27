"""
API模块
=======

本模块提供SubgradeMaster的RESTful API接口。

基于FastAPI框架实现，提供以下功能：

端点分组:
    - /api/v1/projects: 项目管理
    - /api/v1/projects/{id}/soil-samples: 土样管理
    - /api/v1/projects/{id}/monitoring-points: 监测点管理
    - /api/v1/projects/{id}/warnings: 预警管理
    - /api/v1/analysis: 工程分析
    - /api/v1/system: 系统管理

启动服务器:
    >>> from subgrade_master.api import run_server
    >>> run_server(host="0.0.0.0", port=8000)

或使用命令行:
    $ python -m subgrade_master.api.app
    $ uvicorn subgrade_master.api.app:app --reload

API文档:
    启动后访问 http://localhost:8000/docs 查看交互式API文档
"""

from subgrade_master.api.app import app, create_app, run_server

__all__ = [
    "app",
    "create_app",
    "run_server",
]
