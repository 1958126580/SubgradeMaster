"""
数据库模块
==========

本模块提供数据持久化功能，基于SQLAlchemy ORM实现。

支持的数据库:
    - SQLite（默认，适用于开发和小型部署）
    - PostgreSQL（推荐，适用于生产环境）
    - MySQL/MariaDB

主要组件:
    - DatabaseManager: 数据库连接管理
    - BaseRepository: 数据仓库基类
    - 各实体仓库: ProjectRepository, SoilSampleRepository等

使用示例:
    >>> from subgrade_master.database import init_db, get_session, ProjectRepository
    >>>
    >>> # 初始化数据库
    >>> init_db("sqlite:///data.db")
    >>>
    >>> # 使用会话
    >>> with get_session() as session:
    ...     repo = ProjectRepository(session)
    ...     project = repo.get_by_code("PRJ001")
    ...     print(project.name)
    >>>
    >>> # 创建项目
    >>> with get_session() as session:
    ...     repo = ProjectRepository(session)
    ...     project = Project(
    ...         project_code="PRJ001",
    ...         name="测试项目"
    ...     )
    ...     repo.create(project)
"""

from subgrade_master.database.models import (
    Base,
    ProjectStatus,
    Project,
    SoilSample,
    MonitoringPointRecord,
    MeasurementRecord,
    LoadCaseRecord,
    SettlementRecord,
    WarningEventRecord,
    RiskAssessmentRecord,
    AuditLog,
)

from subgrade_master.database.session import (
    DatabaseManager,
    get_db,
    init_db,
    get_session,
)

from subgrade_master.database.repository import (
    BaseRepository,
    ProjectRepository,
    SoilSampleRepository,
    MonitoringPointRepository,
    MeasurementRepository,
    WarningEventRepository,
    AuditLogRepository,
)

__all__ = [
    # 基类
    "Base",
    # 模型
    "ProjectStatus",
    "Project",
    "SoilSample",
    "MonitoringPointRecord",
    "MeasurementRecord",
    "LoadCaseRecord",
    "SettlementRecord",
    "WarningEventRecord",
    "RiskAssessmentRecord",
    "AuditLog",
    # 会话管理
    "DatabaseManager",
    "get_db",
    "init_db",
    "get_session",
    # 仓库
    "BaseRepository",
    "ProjectRepository",
    "SoilSampleRepository",
    "MonitoringPointRepository",
    "MeasurementRepository",
    "WarningEventRepository",
    "AuditLogRepository",
]
