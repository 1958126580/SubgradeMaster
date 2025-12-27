"""
数据库会话管理
==============

本模块提供数据库连接和会话管理功能。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session, scoped_session
from sqlalchemy.pool import StaticPool
from loguru import logger

from subgrade_master.database.models import Base
from subgrade_master.core.config import get_settings


class DatabaseManager:
    """
    数据库管理器

    提供数据库连接管理、会话管理和事务支持。

    属性:
        engine: SQLAlchemy引擎
        session_factory: 会话工厂
        scoped_session: 线程安全会话

    方法:
        initialize: 初始化数据库
        create_session: 创建会话
        get_session: 获取当前会话
        close: 关闭连接
    """

    _instance: Optional[DatabaseManager] = None

    def __new__(cls) -> DatabaseManager:
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """初始化数据库管理器"""
        if self._initialized:
            return

        settings = get_settings()
        self._url = settings.database.connection_string
        self._echo = settings.database.echo
        self._pool_size = settings.database.pool_size
        self._max_overflow = settings.database.max_overflow

        self._engine: Optional[Engine] = None
        self._session_factory: Optional[sessionmaker] = None
        self._scoped_session: Optional[scoped_session] = None

        self._initialized = True
        logger.debug("数据库管理器已创建")

    def initialize(
        self,
        url: Optional[str] = None,
        echo: bool = False,
        create_tables: bool = True
    ) -> None:
        """
        初始化数据库连接

        参数:
            url: 数据库URL（覆盖配置）
            echo: 是否输出SQL
            create_tables: 是否创建表
        """
        if url:
            self._url = url

        # 创建引擎
        if self._url.startswith("sqlite"):
            # SQLite特殊配置
            self._engine = create_engine(
                self._url,
                echo=echo or self._echo,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool if ":memory:" in self._url else None
            )
            # 启用外键支持
            @event.listens_for(self._engine, "connect")
            def set_sqlite_pragma(dbapi_connection, connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()
        else:
            # 其他数据库
            self._engine = create_engine(
                self._url,
                echo=echo or self._echo,
                pool_size=self._pool_size,
                max_overflow=self._max_overflow,
                pool_pre_ping=True  # 连接健康检查
            )

        # 创建会话工厂
        self._session_factory = sessionmaker(
            bind=self._engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False
        )

        # 创建线程安全会话
        self._scoped_session = scoped_session(self._session_factory)

        # 创建表
        if create_tables:
            Base.metadata.create_all(self._engine)
            logger.info("数据库表已创建")

        logger.info(f"数据库已初始化: {self._url.split('@')[-1] if '@' in self._url else self._url}")

    @property
    def engine(self) -> Engine:
        """获取数据库引擎"""
        if self._engine is None:
            raise RuntimeError("数据库未初始化，请先调用 initialize()")
        return self._engine

    @property
    def session_factory(self) -> sessionmaker:
        """获取会话工厂"""
        if self._session_factory is None:
            raise RuntimeError("数据库未初始化，请先调用 initialize()")
        return self._session_factory

    def create_session(self) -> Session:
        """
        创建新会话

        返回:
            Session: 数据库会话
        """
        return self.session_factory()

    def get_session(self) -> Session:
        """
        获取当前线程的会话

        返回:
            Session: 线程安全会话
        """
        if self._scoped_session is None:
            raise RuntimeError("数据库未初始化，请先调用 initialize()")
        return self._scoped_session()

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """
        会话上下文管理器

        自动处理提交和回滚。

        用法:
            with db.session_scope() as session:
                session.add(obj)
        """
        session = self.create_session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def remove_session(self) -> None:
        """移除当前线程会话"""
        if self._scoped_session:
            self._scoped_session.remove()

    def close(self) -> None:
        """关闭数据库连接"""
        if self._scoped_session:
            self._scoped_session.remove()
        if self._engine:
            self._engine.dispose()
            logger.info("数据库连接已关闭")

    def drop_all(self) -> None:
        """删除所有表（危险操作）"""
        if self._engine:
            Base.metadata.drop_all(self._engine)
            logger.warning("所有数据库表已删除")

    def health_check(self) -> bool:
        """
        健康检查

        返回:
            是否健康
        """
        try:
            with self.engine.connect() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception as e:
            logger.error(f"数据库健康检查失败: {e}")
            return False


# 全局数据库管理器实例
_db_manager: Optional[DatabaseManager] = None


def get_db() -> DatabaseManager:
    """
    获取数据库管理器

    返回:
        DatabaseManager: 数据库管理器实例
    """
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def init_db(
    url: Optional[str] = None,
    echo: bool = False,
    create_tables: bool = True
) -> DatabaseManager:
    """
    初始化数据库

    参数:
        url: 数据库URL
        echo: 是否输出SQL
        create_tables: 是否创建表

    返回:
        DatabaseManager: 数据库管理器实例
    """
    db = get_db()
    db.initialize(url=url, echo=echo, create_tables=create_tables)
    return db


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """
    获取数据库会话上下文

    用法:
        with get_session() as session:
            result = session.query(Model).all()
    """
    db = get_db()
    with db.session_scope() as session:
        yield session
