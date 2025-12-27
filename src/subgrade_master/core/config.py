"""
系统配置管理模块
================

本模块提供SubgradeMaster系统的全局配置管理功能，包括：

主要类:
    - Settings: 系统配置类，管理所有配置项
    - ComputeSettings: 计算相关配置
    - DatabaseSettings: 数据库配置
    - APISettings: API服务配置
    - LoggingSettings: 日志配置

配置来源:
    1. 环境变量（优先级最高）
    2. 配置文件（config/settings.yaml）
    3. 默认值

使用方式:
    >>> from subgrade_master.core.config import get_settings
    >>> settings = get_settings()
    >>> print(settings.compute.use_gpu)
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ComputeBackend(str, Enum):
    """
    计算后端枚举类

    定义可用的计算后端类型：
        - CPU: 使用NumPy进行CPU计算
        - GPU: 使用CuPy进行GPU计算
        - AUTO: 自动检测并选择最优后端
    """
    CPU = "cpu"
    GPU = "gpu"
    AUTO = "auto"


class LogLevel(str, Enum):
    """
    日志级别枚举类

    支持的日志级别：
        - DEBUG: 调试信息
        - INFO: 一般信息
        - WARNING: 警告信息
        - ERROR: 错误信息
        - CRITICAL: 严重错误
    """
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ComputeSettings(BaseModel):
    """
    计算引擎配置类

    管理与数值计算相关的所有配置项，包括计算后端选择、
    并行计算参数、精度控制等。

    属性:
        backend: 计算后端类型（cpu/gpu/auto）
        num_workers: 并行计算工作进程数
        chunk_size: 数据分块大小
        precision: 计算精度（float32/float64）
        use_jit: 是否启用JIT编译
        gpu_memory_fraction: GPU显存使用比例
        enable_cache: 是否启用计算结果缓存
        cache_size_mb: 缓存大小（MB）
    """

    backend: ComputeBackend = Field(
        default=ComputeBackend.AUTO,
        description="计算后端类型"
    )
    num_workers: int = Field(
        default=-1,
        ge=-1,
        description="并行工作进程数，-1表示自动检测CPU核心数"
    )
    chunk_size: int = Field(
        default=10000,
        gt=0,
        description="数据分块处理的块大小"
    )
    precision: Literal["float32", "float64"] = Field(
        default="float64",
        description="计算精度"
    )
    use_jit: bool = Field(
        default=True,
        description="是否启用Numba JIT编译加速"
    )
    gpu_memory_fraction: float = Field(
        default=0.8,
        ge=0.1,
        le=1.0,
        description="GPU显存使用比例（0.1-1.0）"
    )
    enable_cache: bool = Field(
        default=True,
        description="是否启用计算结果缓存"
    )
    cache_size_mb: int = Field(
        default=512,
        gt=0,
        description="计算结果缓存大小（MB）"
    )

    @field_validator("num_workers")
    @classmethod
    def validate_num_workers(cls, v: int) -> int:
        """验证并处理工作进程数"""
        if v == -1:
            # 自动检测CPU核心数
            import multiprocessing
            return max(1, multiprocessing.cpu_count() - 1)
        return v


class DatabaseSettings(BaseModel):
    """
    数据库配置类

    管理数据库连接和操作相关的配置项。

    属性:
        driver: 数据库驱动类型
        host: 数据库主机地址
        port: 数据库端口
        database: 数据库名称
        username: 用户名
        password: 密码
        pool_size: 连接池大小
        echo: 是否输出SQL语句
    """

    driver: str = Field(
        default="sqlite",
        description="数据库驱动类型（sqlite/postgresql/mysql）"
    )
    host: str = Field(
        default="localhost",
        description="数据库主机地址"
    )
    port: int = Field(
        default=5432,
        description="数据库端口"
    )
    database: str = Field(
        default="subgrade_master.db",
        description="数据库名称"
    )
    username: Optional[str] = Field(
        default=None,
        description="数据库用户名"
    )
    password: Optional[str] = Field(
        default=None,
        description="数据库密码"
    )
    pool_size: int = Field(
        default=10,
        gt=0,
        description="数据库连接池大小"
    )
    echo: bool = Field(
        default=False,
        description="是否输出SQL语句（调试用）"
    )

    @property
    def url(self) -> str:
        """
        生成数据库连接URL

        根据配置生成符合SQLAlchemy规范的数据库连接字符串。

        返回:
            数据库连接URL字符串
        """
        if self.driver == "sqlite":
            return f"sqlite:///{self.database}"

        auth = ""
        if self.username:
            auth = self.username
            if self.password:
                auth += f":{self.password}"
            auth += "@"

        return f"{self.driver}://{auth}{self.host}:{self.port}/{self.database}"


class APISettings(BaseModel):
    """
    API服务配置类

    管理RESTful API服务的相关配置。

    属性:
        host: 服务监听地址
        port: 服务端口
        workers: 工作进程数
        reload: 是否启用热重载
        cors_origins: 允许的跨域来源
        api_prefix: API路由前缀
        docs_url: API文档URL
    """

    host: str = Field(
        default="0.0.0.0",
        description="API服务监听地址"
    )
    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="API服务端口"
    )
    workers: int = Field(
        default=4,
        gt=0,
        description="API服务工作进程数"
    )
    reload: bool = Field(
        default=False,
        description="是否启用热重载（开发模式）"
    )
    cors_origins: list[str] = Field(
        default=["*"],
        description="允许的CORS来源"
    )
    api_prefix: str = Field(
        default="/api/v1",
        description="API路由前缀"
    )
    docs_url: str = Field(
        default="/docs",
        description="API文档URL"
    )
    rate_limit: int = Field(
        default=100,
        gt=0,
        description="每分钟请求限制数"
    )


class LoggingSettings(BaseModel):
    """
    日志配置类

    管理系统日志的相关配置。

    属性:
        level: 日志级别
        format: 日志格式
        file_path: 日志文件路径
        rotation: 日志轮转配置
        retention: 日志保留时间
    """

    level: LogLevel = Field(
        default=LogLevel.INFO,
        description="日志级别"
    )
    format: str = Field(
        default="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        description="日志格式"
    )
    file_path: Optional[str] = Field(
        default="logs/subgrade_master.log",
        description="日志文件路径"
    )
    rotation: str = Field(
        default="10 MB",
        description="日志文件轮转大小"
    )
    retention: str = Field(
        default="30 days",
        description="日志保留时间"
    )
    serialize: bool = Field(
        default=False,
        description="是否序列化为JSON格式"
    )


class MonitoringSettings(BaseModel):
    """
    监测配置类

    管理施工监测相关的配置项。

    属性:
        sampling_interval: 数据采样间隔（秒）
        alert_threshold: 预警阈值
        data_retention_days: 数据保留天数
        enable_realtime: 是否启用实时监测
    """

    sampling_interval: float = Field(
        default=60.0,
        gt=0,
        description="数据采样间隔（秒）"
    )
    alert_threshold_settlement: float = Field(
        default=0.02,
        gt=0,
        description="沉降预警阈值（米）"
    )
    alert_threshold_displacement: float = Field(
        default=0.01,
        gt=0,
        description="位移预警阈值（米）"
    )
    data_retention_days: int = Field(
        default=365,
        gt=0,
        description="监测数据保留天数"
    )
    enable_realtime: bool = Field(
        default=True,
        description="是否启用实时监测"
    )
    websocket_port: int = Field(
        default=8001,
        ge=1,
        le=65535,
        description="WebSocket服务端口"
    )


class SafetySettings(BaseModel):
    """
    安全系数配置类

    管理各类工程计算的安全系数。

    属性:
        bearing_capacity: 承载力安全系数
        settlement: 沉降安全系数
        slope_stability: 边坡稳定性安全系数
        foundation: 基础安全系数
    """

    bearing_capacity: float = Field(
        default=2.0,
        gt=1.0,
        description="承载力安全系数"
    )
    settlement: float = Field(
        default=1.5,
        gt=1.0,
        description="沉降安全系数"
    )
    slope_stability: float = Field(
        default=1.3,
        gt=1.0,
        description="边坡稳定性安全系数"
    )
    foundation: float = Field(
        default=1.8,
        gt=1.0,
        description="基础安全系数"
    )
    load_combination: float = Field(
        default=1.2,
        gt=1.0,
        description="荷载组合系数"
    )


class Settings(BaseSettings):
    """
    SubgradeMaster系统主配置类

    整合所有子配置模块，提供统一的配置访问接口。
    支持从环境变量和配置文件加载配置。

    属性:
        app_name: 应用名称
        debug: 调试模式开关
        compute: 计算引擎配置
        database: 数据库配置
        api: API服务配置
        logging: 日志配置
        monitoring: 监测配置
        safety: 安全系数配置

    使用示例:
        >>> settings = Settings()
        >>> print(settings.app_name)
        SubgradeMaster
        >>> print(settings.compute.backend)
        auto
    """

    model_config = SettingsConfigDict(
        env_prefix="SUBGRADE_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # 基础配置
    app_name: str = Field(
        default="SubgradeMaster",
        description="应用名称"
    )
    debug: bool = Field(
        default=False,
        description="调试模式开关"
    )
    environment: Literal["development", "staging", "production"] = Field(
        default="production",
        description="运行环境"
    )
    secret_key: str = Field(
        default="your-secret-key-change-in-production",
        description="应用密钥"
    )

    # 子配置模块
    compute: ComputeSettings = Field(
        default_factory=ComputeSettings,
        description="计算引擎配置"
    )
    database: DatabaseSettings = Field(
        default_factory=DatabaseSettings,
        description="数据库配置"
    )
    api: APISettings = Field(
        default_factory=APISettings,
        description="API服务配置"
    )
    logging: LoggingSettings = Field(
        default_factory=LoggingSettings,
        description="日志配置"
    )
    monitoring: MonitoringSettings = Field(
        default_factory=MonitoringSettings,
        description="监测配置"
    )
    safety: SafetySettings = Field(
        default_factory=SafetySettings,
        description="安全系数配置"
    )

    # 路径配置
    data_dir: Path = Field(
        default=Path("data"),
        description="数据目录路径"
    )
    output_dir: Path = Field(
        default=Path("output"),
        description="输出目录路径"
    )

    def __init__(self, **kwargs):
        """初始化配置，自动创建必要的目录"""
        super().__init__(**kwargs)
        # 确保必要目录存在
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.logging.file_path:
            Path(self.logging.file_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """
    获取系统配置单例

    使用缓存确保全局只有一个配置实例，提高性能并保证配置一致性。

    返回:
        Settings: 系统配置实例

    使用示例:
        >>> settings = get_settings()
        >>> print(settings.compute.backend)
    """
    return Settings()


def reload_settings() -> Settings:
    """
    重新加载系统配置

    清除配置缓存并重新加载，用于配置热更新。

    返回:
        Settings: 新的系统配置实例
    """
    get_settings.cache_clear()
    return get_settings()
