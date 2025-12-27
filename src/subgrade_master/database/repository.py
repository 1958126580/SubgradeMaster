"""
数据仓库模块
============

本模块提供数据访问层，封装数据库CRUD操作。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar
from sqlalchemy import and_, or_, desc
from sqlalchemy.orm import Session
from loguru import logger

from subgrade_master.database.models import (
    Base, Project, ProjectStatus, SoilSample,
    MonitoringPointRecord, MeasurementRecord, LoadCaseRecord,
    SettlementRecord, WarningEventRecord, RiskAssessmentRecord, AuditLog
)
from subgrade_master.database.session import get_db


T = TypeVar("T", bound=Base)


class BaseRepository(ABC, Generic[T]):
    """
    基础仓库抽象类

    提供通用的CRUD操作。

    属性:
        model: 数据模型类
        session: 数据库会话

    方法:
        get: 根据ID获取
        get_all: 获取所有
        create: 创建记录
        update: 更新记录
        delete: 删除记录
        count: 计数
    """

    def __init__(self, session: Optional[Session] = None):
        """
        初始化仓库

        参数:
            session: 数据库会话
        """
        self._session = session

    @property
    @abstractmethod
    def model(self) -> Type[T]:
        """数据模型类"""
        pass

    @property
    def session(self) -> Session:
        """获取会话"""
        if self._session:
            return self._session
        return get_db().get_session()

    def get(self, id: int) -> Optional[T]:
        """
        根据ID获取记录

        参数:
            id: 主键ID

        返回:
            记录对象或None
        """
        return self.session.query(self.model).filter(self.model.id == id).first()

    def get_all(
        self,
        skip: int = 0,
        limit: int = 100,
        order_by: Optional[str] = None,
        desc_order: bool = True
    ) -> List[T]:
        """
        获取所有记录

        参数:
            skip: 跳过数量
            limit: 限制数量
            order_by: 排序字段
            desc_order: 是否降序

        返回:
            记录列表
        """
        query = self.session.query(self.model)

        if order_by and hasattr(self.model, order_by):
            col = getattr(self.model, order_by)
            query = query.order_by(desc(col) if desc_order else col)

        return query.offset(skip).limit(limit).all()

    def create(self, obj: T) -> T:
        """
        创建记录

        参数:
            obj: 模型对象

        返回:
            创建的记录
        """
        self.session.add(obj)
        self.session.flush()
        self.session.refresh(obj)
        logger.debug(f"创建记录: {self.model.__name__}(id={obj.id})")
        return obj

    def create_from_dict(self, data: Dict[str, Any]) -> T:
        """
        从字典创建记录

        参数:
            data: 数据字典

        返回:
            创建的记录
        """
        obj = self.model(**data)
        return self.create(obj)

    def update(self, id: int, data: Dict[str, Any]) -> Optional[T]:
        """
        更新记录

        参数:
            id: 主键ID
            data: 更新数据

        返回:
            更新后的记录
        """
        obj = self.get(id)
        if obj is None:
            return None

        for key, value in data.items():
            if hasattr(obj, key):
                setattr(obj, key, value)

        self.session.flush()
        logger.debug(f"更新记录: {self.model.__name__}(id={id})")
        return obj

    def delete(self, id: int) -> bool:
        """
        删除记录

        参数:
            id: 主键ID

        返回:
            是否成功
        """
        obj = self.get(id)
        if obj is None:
            return False

        self.session.delete(obj)
        logger.debug(f"删除记录: {self.model.__name__}(id={id})")
        return True

    def count(self) -> int:
        """
        计数

        返回:
            记录总数
        """
        return self.session.query(self.model).count()

    def exists(self, id: int) -> bool:
        """
        检查记录是否存在

        参数:
            id: 主键ID

        返回:
            是否存在
        """
        return self.session.query(self.model).filter(self.model.id == id).count() > 0


class ProjectRepository(BaseRepository[Project]):
    """
    项目仓库

    提供项目相关的数据库操作。
    """

    @property
    def model(self) -> Type[Project]:
        return Project

    def get_by_code(self, code: str) -> Optional[Project]:
        """根据项目编号获取"""
        return self.session.query(Project).filter(Project.project_code == code).first()

    def get_by_status(self, status: ProjectStatus) -> List[Project]:
        """根据状态获取项目列表"""
        return self.session.query(Project).filter(Project.status == status).all()

    def search(
        self,
        keyword: Optional[str] = None,
        status: Optional[ProjectStatus] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Project]:
        """
        搜索项目

        参数:
            keyword: 关键词（搜索名称和描述）
            status: 状态筛选
            start_date: 开始日期筛选
            end_date: 结束日期筛选

        返回:
            项目列表
        """
        query = self.session.query(Project)

        if keyword:
            query = query.filter(
                or_(
                    Project.name.contains(keyword),
                    Project.description.contains(keyword),
                    Project.project_code.contains(keyword)
                )
            )

        if status:
            query = query.filter(Project.status == status)

        if start_date:
            query = query.filter(Project.start_date >= start_date)

        if end_date:
            query = query.filter(Project.end_date <= end_date)

        return query.order_by(desc(Project.created_at)).all()


class SoilSampleRepository(BaseRepository[SoilSample]):
    """
    土样仓库

    提供土样数据的数据库操作。
    """

    @property
    def model(self) -> Type[SoilSample]:
        return SoilSample

    def get_by_project(self, project_id: int) -> List[SoilSample]:
        """根据项目获取土样列表"""
        return self.session.query(SoilSample).filter(
            SoilSample.project_id == project_id
        ).order_by(SoilSample.sample_date).all()

    def get_by_sample_id(self, project_id: int, sample_id: str) -> Optional[SoilSample]:
        """根据样本编号获取"""
        return self.session.query(SoilSample).filter(
            and_(
                SoilSample.project_id == project_id,
                SoilSample.sample_id == sample_id
            )
        ).first()

    def get_by_soil_type(self, project_id: int, soil_type: str) -> List[SoilSample]:
        """根据土类获取"""
        return self.session.query(SoilSample).filter(
            and_(
                SoilSample.project_id == project_id,
                SoilSample.soil_type == soil_type
            )
        ).all()

    def get_by_depth_range(
        self,
        project_id: int,
        min_depth: float,
        max_depth: float
    ) -> List[SoilSample]:
        """根据深度范围获取"""
        return self.session.query(SoilSample).filter(
            and_(
                SoilSample.project_id == project_id,
                SoilSample.depth >= min_depth,
                SoilSample.depth <= max_depth
            )
        ).order_by(SoilSample.depth).all()


class MonitoringPointRepository(BaseRepository[MonitoringPointRecord]):
    """
    监测点仓库

    提供监测点的数据库操作。
    """

    @property
    def model(self) -> Type[MonitoringPointRecord]:
        return MonitoringPointRecord

    def get_by_project(self, project_id: int) -> List[MonitoringPointRecord]:
        """根据项目获取监测点列表"""
        return self.session.query(MonitoringPointRecord).filter(
            MonitoringPointRecord.project_id == project_id
        ).all()

    def get_by_point_id(
        self,
        project_id: int,
        point_id: str
    ) -> Optional[MonitoringPointRecord]:
        """根据监测点编号获取"""
        return self.session.query(MonitoringPointRecord).filter(
            and_(
                MonitoringPointRecord.project_id == project_id,
                MonitoringPointRecord.point_id == point_id
            )
        ).first()

    def get_active_points(self, project_id: int) -> List[MonitoringPointRecord]:
        """获取活跃监测点"""
        return self.session.query(MonitoringPointRecord).filter(
            and_(
                MonitoringPointRecord.project_id == project_id,
                MonitoringPointRecord.is_active == True
            )
        ).all()

    def get_by_type(
        self,
        project_id: int,
        monitoring_type: str
    ) -> List[MonitoringPointRecord]:
        """根据监测类型获取"""
        return self.session.query(MonitoringPointRecord).filter(
            and_(
                MonitoringPointRecord.project_id == project_id,
                MonitoringPointRecord.monitoring_type == monitoring_type
            )
        ).all()


class MeasurementRepository(BaseRepository[MeasurementRecord]):
    """
    测量数据仓库

    提供测量数据的数据库操作。
    """

    @property
    def model(self) -> Type[MeasurementRecord]:
        return MeasurementRecord

    def get_by_point(
        self,
        monitoring_point_id: int,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> List[MeasurementRecord]:
        """根据监测点获取测量数据"""
        query = self.session.query(MeasurementRecord).filter(
            MeasurementRecord.monitoring_point_id == monitoring_point_id
        )

        if start_time:
            query = query.filter(MeasurementRecord.timestamp >= start_time)

        if end_time:
            query = query.filter(MeasurementRecord.timestamp <= end_time)

        return query.order_by(MeasurementRecord.timestamp).all()

    def get_latest(self, monitoring_point_id: int) -> Optional[MeasurementRecord]:
        """获取最新测量数据"""
        return self.session.query(MeasurementRecord).filter(
            MeasurementRecord.monitoring_point_id == monitoring_point_id
        ).order_by(desc(MeasurementRecord.timestamp)).first()

    def get_by_session(self, session_id: str) -> List[MeasurementRecord]:
        """根据期次获取"""
        return self.session.query(MeasurementRecord).filter(
            MeasurementRecord.session_id == session_id
        ).all()

    def get_statistics(
        self,
        monitoring_point_id: int,
        days: int = 30
    ) -> Dict[str, Any]:
        """
        获取统计数据

        参数:
            monitoring_point_id: 监测点ID
            days: 统计天数

        返回:
            统计数据字典
        """
        from sqlalchemy import func

        cutoff = datetime.now() - timedelta(days=days)

        result = self.session.query(
            func.count(MeasurementRecord.id).label("count"),
            func.min(MeasurementRecord.value).label("min"),
            func.max(MeasurementRecord.value).label("max"),
            func.avg(MeasurementRecord.value).label("avg"),
        ).filter(
            and_(
                MeasurementRecord.monitoring_point_id == monitoring_point_id,
                MeasurementRecord.timestamp >= cutoff
            )
        ).first()

        return {
            "count": result.count or 0,
            "min": result.min,
            "max": result.max,
            "avg": result.avg,
        }


class WarningEventRepository(BaseRepository[WarningEventRecord]):
    """
    预警事件仓库

    提供预警事件的数据库操作。
    """

    @property
    def model(self) -> Type[WarningEventRecord]:
        return WarningEventRecord

    def get_by_project(
        self,
        project_id: int,
        resolved: Optional[bool] = None
    ) -> List[WarningEventRecord]:
        """根据项目获取预警事件"""
        query = self.session.query(WarningEventRecord).filter(
            WarningEventRecord.project_id == project_id
        )

        if resolved is not None:
            query = query.filter(WarningEventRecord.resolved == resolved)

        return query.order_by(desc(WarningEventRecord.timestamp)).all()

    def get_by_event_id(self, event_id: str) -> Optional[WarningEventRecord]:
        """根据事件编号获取"""
        return self.session.query(WarningEventRecord).filter(
            WarningEventRecord.event_id == event_id
        ).first()

    def get_active(self, project_id: Optional[int] = None) -> List[WarningEventRecord]:
        """获取活跃预警"""
        query = self.session.query(WarningEventRecord).filter(
            WarningEventRecord.resolved == False
        )

        if project_id:
            query = query.filter(WarningEventRecord.project_id == project_id)

        return query.order_by(desc(WarningEventRecord.timestamp)).all()

    def get_by_level(
        self,
        level: str,
        project_id: Optional[int] = None
    ) -> List[WarningEventRecord]:
        """根据等级获取"""
        query = self.session.query(WarningEventRecord).filter(
            WarningEventRecord.level == level
        )

        if project_id:
            query = query.filter(WarningEventRecord.project_id == project_id)

        return query.order_by(desc(WarningEventRecord.timestamp)).all()

    def acknowledge(self, event_id: str, user: str) -> bool:
        """确认预警"""
        event = self.get_by_event_id(event_id)
        if event:
            event.acknowledged = True
            event.acknowledged_by = user
            event.acknowledged_at = datetime.now()
            return True
        return False

    def resolve(self, event_id: str, notes: str = "") -> bool:
        """解决预警"""
        event = self.get_by_event_id(event_id)
        if event:
            event.resolved = True
            event.resolved_at = datetime.now()
            event.notes = notes
            return True
        return False


class AuditLogRepository(BaseRepository[AuditLog]):
    """
    审计日志仓库

    提供审计日志的数据库操作。
    """

    @property
    def model(self) -> Type[AuditLog]:
        return AuditLog

    def log(
        self,
        action: str,
        user: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        old_value: Optional[Dict] = None,
        new_value: Optional[Dict] = None,
        ip_address: Optional[str] = None
    ) -> AuditLog:
        """
        记录审计日志

        参数:
            action: 操作
            user: 用户
            resource_type: 资源类型
            resource_id: 资源ID
            old_value: 旧值
            new_value: 新值
            ip_address: IP地址

        返回:
            审计日志记录
        """
        log = AuditLog(
            action=action,
            user=user,
            resource_type=resource_type,
            resource_id=resource_id,
            old_value=old_value,
            new_value=new_value,
            ip_address=ip_address
        )
        return self.create(log)

    def get_by_user(
        self,
        user: str,
        limit: int = 100
    ) -> List[AuditLog]:
        """根据用户获取日志"""
        return self.session.query(AuditLog).filter(
            AuditLog.user == user
        ).order_by(desc(AuditLog.timestamp)).limit(limit).all()

    def get_by_resource(
        self,
        resource_type: str,
        resource_id: str
    ) -> List[AuditLog]:
        """根据资源获取日志"""
        return self.session.query(AuditLog).filter(
            and_(
                AuditLog.resource_type == resource_type,
                AuditLog.resource_id == resource_id
            )
        ).order_by(desc(AuditLog.timestamp)).all()

    def get_recent(
        self,
        hours: int = 24,
        limit: int = 1000
    ) -> List[AuditLog]:
        """获取最近日志"""
        cutoff = datetime.now() - timedelta(hours=hours)
        return self.session.query(AuditLog).filter(
            AuditLog.timestamp >= cutoff
        ).order_by(desc(AuditLog.timestamp)).limit(limit).all()
