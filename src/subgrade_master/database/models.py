"""
数据库模型定义
==============

本模块定义SQLAlchemy ORM数据模型。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum

from sqlalchemy import (
    Column, Integer, Float, String, Text, Boolean, DateTime,
    ForeignKey, JSON, Enum as SQLEnum, Index, UniqueConstraint
)
from sqlalchemy.orm import relationship, declarative_base
from sqlalchemy.sql import func

Base = declarative_base()


class ProjectStatus(str, Enum):
    """项目状态枚举"""
    PLANNING = "planning"        # 规划中
    CONSTRUCTION = "construction"  # 施工中
    COMPLETED = "completed"      # 已完工
    MAINTENANCE = "maintenance"  # 维护中
    ARCHIVED = "archived"        # 已归档


class Project(Base):
    """
    项目表

    存储路基工程项目基本信息。

    字段:
        id: 主键
        project_code: 项目编号
        name: 项目名称
        description: 项目描述
        location: 位置
        start_date: 开始日期
        end_date: 结束日期
        status: 项目状态
        manager: 项目负责人
        metadata: 元数据
        created_at: 创建时间
        updated_at: 更新时间
    """
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_code = Column(String(50), unique=True, nullable=False, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text)
    location = Column(String(500))
    start_date = Column(DateTime)
    end_date = Column(DateTime)
    status = Column(SQLEnum(ProjectStatus), default=ProjectStatus.PLANNING)
    manager = Column(String(100))
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    # 关系
    soil_samples = relationship("SoilSample", back_populates="project", cascade="all, delete-orphan")
    monitoring_points = relationship("MonitoringPointRecord", back_populates="project", cascade="all, delete-orphan")
    load_cases = relationship("LoadCaseRecord", back_populates="project", cascade="all, delete-orphan")
    settlement_records = relationship("SettlementRecord", back_populates="project", cascade="all, delete-orphan")
    warning_events = relationship("WarningEventRecord", back_populates="project", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Project(id={self.id}, code={self.project_code}, name={self.name})>"


class SoilSample(Base):
    """
    土样表

    存储土工试验样本数据。

    字段:
        id: 主键
        project_id: 项目ID
        sample_id: 样本编号
        location: 取样位置
        depth: 取样深度 (m)
        sample_date: 取样日期
        soil_type: 土类
        natural_moisture: 天然含水率 (%)
        liquid_limit: 液限 (%)
        plastic_limit: 塑限 (%)
        specific_gravity: 比重
        dry_density: 干密度 (g/cm³)
        wet_density: 湿密度 (g/cm³)
        void_ratio: 孔隙比
        cohesion: 黏聚力 (kPa)
        friction_angle: 内摩擦角 (度)
        compression_index: 压缩指数
        cv: 固结系数 (m²/s)
        permeability: 渗透系数 (m/s)
        cbr: CBR值 (%)
        classification_uscs: USCS分类
        classification_aashto: AASHTO分类
        test_results: 详细试验结果 (JSON)
        notes: 备注
        created_at: 创建时间
    """
    __tablename__ = "soil_samples"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    sample_id = Column(String(50), nullable=False)
    location = Column(String(200))
    depth = Column(Float)
    sample_date = Column(DateTime)
    soil_type = Column(String(50))

    # 物理性质
    natural_moisture = Column(Float)
    liquid_limit = Column(Float)
    plastic_limit = Column(Float)
    specific_gravity = Column(Float)
    dry_density = Column(Float)
    wet_density = Column(Float)
    void_ratio = Column(Float)

    # 力学性质
    cohesion = Column(Float)
    friction_angle = Column(Float)
    compression_index = Column(Float)
    cv = Column(Float)
    permeability = Column(Float)
    cbr = Column(Float)

    # 分类
    classification_uscs = Column(String(10))
    classification_aashto = Column(String(20))

    # 详细数据
    test_results = Column(JSON, default=dict)
    notes = Column(Text)
    created_at = Column(DateTime, default=func.now())

    # 关系
    project = relationship("Project", back_populates="soil_samples")

    __table_args__ = (
        UniqueConstraint("project_id", "sample_id", name="uq_project_sample"),
        Index("ix_soil_sample_type", "soil_type"),
    )

    def __repr__(self):
        return f"<SoilSample(id={self.id}, sample_id={self.sample_id})>"


class MonitoringPointRecord(Base):
    """
    监测点表

    存储监测点信息。

    字段:
        id: 主键
        project_id: 项目ID
        point_id: 监测点编号
        name: 监测点名称
        monitoring_type: 监测类型
        x, y, z: 坐标
        install_date: 安装日期
        is_active: 是否启用
        thresholds: 预警阈值 (JSON)
        metadata: 元数据
        created_at: 创建时间
    """
    __tablename__ = "monitoring_points"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    point_id = Column(String(50), nullable=False)
    name = Column(String(200))
    monitoring_type = Column(String(50))
    x = Column(Float)
    y = Column(Float)
    z = Column(Float)
    install_date = Column(DateTime)
    is_active = Column(Boolean, default=True)
    thresholds = Column(JSON, default=dict)
    metadata = Column(JSON, default=dict)
    created_at = Column(DateTime, default=func.now())

    # 关系
    project = relationship("Project", back_populates="monitoring_points")
    measurements = relationship("MeasurementRecord", back_populates="monitoring_point", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("project_id", "point_id", name="uq_project_point"),
        Index("ix_monitoring_point_type", "monitoring_type"),
    )

    def __repr__(self):
        return f"<MonitoringPointRecord(id={self.id}, point_id={self.point_id})>"


class MeasurementRecord(Base):
    """
    测量数据表

    存储监测测量数据。

    字段:
        id: 主键
        monitoring_point_id: 监测点ID
        session_id: 期次编号
        timestamp: 测量时间
        value: 测量值
        cumulative: 累计值
        rate: 变化速率
        operator: 操作人员
        quality: 数据质量等级
        notes: 备注
        created_at: 创建时间
    """
    __tablename__ = "measurements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    monitoring_point_id = Column(Integer, ForeignKey("monitoring_points.id"), nullable=False, index=True)
    session_id = Column(String(50))
    timestamp = Column(DateTime, nullable=False, index=True)
    value = Column(Float, nullable=False)
    cumulative = Column(Float)
    rate = Column(Float)
    operator = Column(String(100))
    quality = Column(String(20))
    notes = Column(Text)
    created_at = Column(DateTime, default=func.now())

    # 关系
    monitoring_point = relationship("MonitoringPointRecord", back_populates="measurements")

    __table_args__ = (
        Index("ix_measurement_session", "session_id"),
    )

    def __repr__(self):
        return f"<MeasurementRecord(id={self.id}, timestamp={self.timestamp})>"


class LoadCaseRecord(Base):
    """
    荷载工况表

    存储荷载计算工况。

    字段:
        id: 主键
        project_id: 项目ID
        case_id: 工况编号
        name: 工况名称
        description: 描述
        loads: 荷载数据 (JSON)
        stress_results: 应力计算结果 (JSON)
        created_at: 创建时间
    """
    __tablename__ = "load_cases"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    case_id = Column(String(50), nullable=False)
    name = Column(String(200))
    description = Column(Text)
    loads = Column(JSON, default=list)
    stress_results = Column(JSON, default=dict)
    created_at = Column(DateTime, default=func.now())

    # 关系
    project = relationship("Project", back_populates="load_cases")

    __table_args__ = (
        UniqueConstraint("project_id", "case_id", name="uq_project_case"),
    )

    def __repr__(self):
        return f"<LoadCaseRecord(id={self.id}, case_id={self.case_id})>"


class SettlementRecord(Base):
    """
    沉降记录表

    存储沉降预测和实测数据。

    字段:
        id: 主键
        project_id: 项目ID
        point_id: 位置标识
        record_type: 记录类型 (predicted/measured)
        timestamp: 时间
        value: 沉降值 (m)
        immediate: 瞬时沉降 (m)
        consolidation: 固结沉降 (m)
        secondary: 次固结沉降 (m)
        method: 计算/预测方法
        parameters: 计算参数 (JSON)
        created_at: 创建时间
    """
    __tablename__ = "settlement_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    point_id = Column(String(50))
    record_type = Column(String(20), nullable=False)  # predicted / measured
    timestamp = Column(DateTime, nullable=False, index=True)
    value = Column(Float)
    immediate = Column(Float)
    consolidation = Column(Float)
    secondary = Column(Float)
    method = Column(String(50))
    parameters = Column(JSON, default=dict)
    created_at = Column(DateTime, default=func.now())

    # 关系
    project = relationship("Project", back_populates="settlement_records")

    __table_args__ = (
        Index("ix_settlement_type", "record_type"),
    )

    def __repr__(self):
        return f"<SettlementRecord(id={self.id}, type={self.record_type})>"


class WarningEventRecord(Base):
    """
    预警事件表

    存储风险预警事件。

    字段:
        id: 主键
        project_id: 项目ID
        event_id: 事件编号
        timestamp: 发生时间
        level: 风险等级
        category: 风险类别
        source: 来源
        message: 预警消息
        current_value: 当前值
        threshold: 阈值
        acknowledged: 是否确认
        acknowledged_by: 确认人
        acknowledged_at: 确认时间
        resolved: 是否解决
        resolved_at: 解决时间
        notes: 备注
        created_at: 创建时间
    """
    __tablename__ = "warning_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    event_id = Column(String(50), nullable=False, unique=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    level = Column(String(20), nullable=False)
    category = Column(String(50))
    source = Column(String(200))
    message = Column(Text)
    current_value = Column(Float)
    threshold = Column(Float)
    acknowledged = Column(Boolean, default=False)
    acknowledged_by = Column(String(100))
    acknowledged_at = Column(DateTime)
    resolved = Column(Boolean, default=False)
    resolved_at = Column(DateTime)
    notes = Column(Text)
    created_at = Column(DateTime, default=func.now())

    # 关系
    project = relationship("Project", back_populates="warning_events")

    __table_args__ = (
        Index("ix_warning_level", "level"),
        Index("ix_warning_resolved", "resolved"),
    )

    def __repr__(self):
        return f"<WarningEventRecord(id={self.id}, event_id={self.event_id})>"


class RiskAssessmentRecord(Base):
    """
    风险评估记录表

    存储风险评估结果。

    字段:
        id: 主键
        project_id: 项目ID
        assessment_id: 评估编号
        timestamp: 评估时间
        overall_level: 总体风险等级
        overall_score: 总体风险分数
        indicators: 风险指标 (JSON)
        factors: 风险因素 (JSON)
        recommendations: 建议措施 (JSON)
        notes: 备注
        created_at: 创建时间
    """
    __tablename__ = "risk_assessments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    assessment_id = Column(String(50), nullable=False, unique=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    overall_level = Column(String(20))
    overall_score = Column(Float)
    indicators = Column(JSON, default=list)
    factors = Column(JSON, default=list)
    recommendations = Column(JSON, default=list)
    notes = Column(Text)
    created_at = Column(DateTime, default=func.now())

    def __repr__(self):
        return f"<RiskAssessmentRecord(id={self.id}, assessment_id={self.assessment_id})>"


class AuditLog(Base):
    """
    审计日志表

    记录系统操作日志。

    字段:
        id: 主键
        timestamp: 时间戳
        user: 用户
        action: 操作
        resource_type: 资源类型
        resource_id: 资源ID
        old_value: 旧值
        new_value: 新值
        ip_address: IP地址
        user_agent: 用户代理
    """
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=func.now(), index=True)
    user = Column(String(100))
    action = Column(String(50), nullable=False)
    resource_type = Column(String(50))
    resource_id = Column(String(100))
    old_value = Column(JSON)
    new_value = Column(JSON)
    ip_address = Column(String(50))
    user_agent = Column(String(500))

    __table_args__ = (
        Index("ix_audit_user", "user"),
        Index("ix_audit_action", "action"),
    )

    def __repr__(self):
        return f"<AuditLog(id={self.id}, action={self.action})>"
