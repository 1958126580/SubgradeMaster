"""
API数据模式定义
===============

本模块定义FastAPI请求和响应的Pydantic模型。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict


# ============== 通用模式 ==============

class ResponseBase(BaseModel):
    """响应基类"""
    success: bool = True
    message: str = ""


class PaginatedResponse(ResponseBase):
    """分页响应"""
    total: int = 0
    page: int = 1
    page_size: int = 20
    data: List[Any] = []


class ErrorResponse(BaseModel):
    """错误响应"""
    success: bool = False
    error_code: str
    message: str
    details: Optional[Dict[str, Any]] = None


# ============== 项目相关 ==============

class ProjectStatusEnum(str, Enum):
    """项目状态枚举"""
    PLANNING = "planning"
    CONSTRUCTION = "construction"
    COMPLETED = "completed"
    MAINTENANCE = "maintenance"
    ARCHIVED = "archived"


class ProjectCreate(BaseModel):
    """创建项目请求"""
    project_code: str = Field(..., min_length=1, max_length=50, description="项目编号")
    name: str = Field(..., min_length=1, max_length=200, description="项目名称")
    description: Optional[str] = Field(None, description="项目描述")
    location: Optional[str] = Field(None, description="位置")
    start_date: Optional[datetime] = Field(None, description="开始日期")
    end_date: Optional[datetime] = Field(None, description="结束日期")
    manager: Optional[str] = Field(None, description="项目负责人")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="元数据")


class ProjectUpdate(BaseModel):
    """更新项目请求"""
    name: Optional[str] = Field(None, max_length=200)
    description: Optional[str] = None
    location: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    status: Optional[ProjectStatusEnum] = None
    manager: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class ProjectResponse(BaseModel):
    """项目响应"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_code: str
    name: str
    description: Optional[str] = None
    location: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    status: str
    manager: Optional[str] = None
    metadata: Dict[str, Any] = {}
    created_at: datetime
    updated_at: datetime


# ============== 土样相关 ==============

class SoilSampleCreate(BaseModel):
    """创建土样请求"""
    sample_id: str = Field(..., description="样本编号")
    location: Optional[str] = Field(None, description="取样位置")
    depth: Optional[float] = Field(None, ge=0, description="取样深度 (m)")
    sample_date: Optional[datetime] = Field(None, description="取样日期")
    soil_type: Optional[str] = Field(None, description="土类")

    # 物理性质
    natural_moisture: Optional[float] = Field(None, ge=0, description="天然含水率 (%)")
    liquid_limit: Optional[float] = Field(None, ge=0, description="液限 (%)")
    plastic_limit: Optional[float] = Field(None, ge=0, description="塑限 (%)")
    specific_gravity: Optional[float] = Field(None, ge=2.0, le=3.0, description="比重")
    dry_density: Optional[float] = Field(None, ge=1.0, le=3.0, description="干密度 (g/cm³)")
    wet_density: Optional[float] = Field(None, ge=1.0, le=3.0, description="湿密度 (g/cm³)")

    # 力学性质
    cohesion: Optional[float] = Field(None, ge=0, description="黏聚力 (kPa)")
    friction_angle: Optional[float] = Field(None, ge=0, le=90, description="内摩擦角 (度)")
    compression_index: Optional[float] = Field(None, description="压缩指数")
    cv: Optional[float] = Field(None, description="固结系数 (m²/s)")
    permeability: Optional[float] = Field(None, description="渗透系数 (m/s)")
    cbr: Optional[float] = Field(None, ge=0, description="CBR值 (%)")

    # 分类
    classification_uscs: Optional[str] = Field(None, description="USCS分类")
    classification_aashto: Optional[str] = Field(None, description="AASHTO分类")

    test_results: Optional[Dict[str, Any]] = Field(default_factory=dict, description="详细试验结果")
    notes: Optional[str] = Field(None, description="备注")


class SoilSampleResponse(BaseModel):
    """土样响应"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    sample_id: str
    location: Optional[str] = None
    depth: Optional[float] = None
    sample_date: Optional[datetime] = None
    soil_type: Optional[str] = None
    natural_moisture: Optional[float] = None
    liquid_limit: Optional[float] = None
    plastic_limit: Optional[float] = None
    specific_gravity: Optional[float] = None
    dry_density: Optional[float] = None
    wet_density: Optional[float] = None
    cohesion: Optional[float] = None
    friction_angle: Optional[float] = None
    compression_index: Optional[float] = None
    cv: Optional[float] = None
    permeability: Optional[float] = None
    cbr: Optional[float] = None
    classification_uscs: Optional[str] = None
    classification_aashto: Optional[str] = None
    test_results: Dict[str, Any] = {}
    notes: Optional[str] = None
    created_at: datetime


# ============== 监测点相关 ==============

class MonitoringTypeEnum(str, Enum):
    """监测类型枚举"""
    SETTLEMENT = "settlement"
    HORIZONTAL_DISPLACEMENT = "horizontal_displacement"
    DEEP_DISPLACEMENT = "deep_displacement"
    PORE_PRESSURE = "pore_pressure"
    LAYERED_SETTLEMENT = "layered_settlement"


class MonitoringPointCreate(BaseModel):
    """创建监测点请求"""
    point_id: str = Field(..., description="监测点编号")
    name: Optional[str] = Field(None, description="监测点名称")
    monitoring_type: MonitoringTypeEnum = Field(..., description="监测类型")
    x: float = Field(..., description="X坐标")
    y: float = Field(..., description="Y坐标")
    z: float = Field(0, description="Z坐标")
    install_date: Optional[datetime] = Field(None, description="安装日期")
    thresholds: Optional[Dict[str, float]] = Field(default_factory=dict, description="预警阈值")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="元数据")


class MonitoringPointResponse(BaseModel):
    """监测点响应"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    point_id: str
    name: Optional[str] = None
    monitoring_type: str
    x: float
    y: float
    z: float
    install_date: Optional[datetime] = None
    is_active: bool
    thresholds: Dict[str, float] = {}
    metadata: Dict[str, Any] = {}
    created_at: datetime


# ============== 测量数据相关 ==============

class MeasurementCreate(BaseModel):
    """创建测量数据请求"""
    timestamp: Optional[datetime] = Field(None, description="测量时间")
    value: float = Field(..., description="测量值")
    operator: Optional[str] = Field(None, description="操作人员")
    quality: Optional[str] = Field(None, description="数据质量等级")
    notes: Optional[str] = Field(None, description="备注")


class MeasurementBatchCreate(BaseModel):
    """批量创建测量数据请求"""
    session_id: Optional[str] = Field(None, description="期次编号")
    timestamp: Optional[datetime] = Field(None, description="测量时间")
    data: Dict[str, float] = Field(..., description="监测点编号到测量值的字典")
    operator: Optional[str] = Field(None, description="操作人员")


class MeasurementResponse(BaseModel):
    """测量数据响应"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    monitoring_point_id: int
    session_id: Optional[str] = None
    timestamp: datetime
    value: float
    cumulative: Optional[float] = None
    rate: Optional[float] = None
    operator: Optional[str] = None
    quality: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime


# ============== 预警相关 ==============

class RiskLevelEnum(str, Enum):
    """风险等级枚举"""
    SAFE = "safe"
    ATTENTION = "attention"
    WARNING = "warning"
    ALARM = "alarm"
    CRITICAL = "critical"


class RiskCategoryEnum(str, Enum):
    """风险类别枚举"""
    SETTLEMENT = "settlement"
    STABILITY = "stability"
    DEFORMATION = "deformation"
    GROUNDWATER = "groundwater"
    CONSTRUCTION = "construction"


class WarningEventResponse(BaseModel):
    """预警事件响应"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    event_id: str
    timestamp: datetime
    level: str
    category: Optional[str] = None
    source: Optional[str] = None
    message: Optional[str] = None
    current_value: Optional[float] = None
    threshold: Optional[float] = None
    acknowledged: bool
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    resolved: bool
    resolved_at: Optional[datetime] = None
    notes: Optional[str] = None
    created_at: datetime


class WarningAcknowledge(BaseModel):
    """确认预警请求"""
    user: str = Field(..., description="确认人")


class WarningResolve(BaseModel):
    """解决预警请求"""
    notes: Optional[str] = Field(None, description="备注")


# ============== 分析相关 ==============

class RiskEvaluationRequest(BaseModel):
    """风险评估请求"""
    settlement_cumulative: Optional[float] = Field(None, description="累计沉降 (mm)")
    settlement_rate: Optional[float] = Field(None, description="沉降速率 (mm/d)")
    settlement_predicted: Optional[float] = Field(None, description="预测最终沉降 (mm)")
    horizontal_displacement: Optional[float] = Field(None, description="水平位移 (mm)")
    deep_displacement: Optional[float] = Field(None, description="深层位移 (mm)")
    pore_pressure: Optional[float] = Field(None, description="孔隙水压力 (kPa)")
    safety_factor: Optional[float] = Field(None, description="安全系数")
    bearing_utilization: Optional[float] = Field(None, description="承载力利用率 (%)")


class RiskAssessmentResponse(BaseModel):
    """风险评估响应"""
    assessment_id: str
    timestamp: datetime
    overall_level: str
    overall_score: float
    indicators: List[Dict[str, Any]]
    factors: List[Dict[str, Any]]
    recommendations: List[str]


class SettlementPredictionRequest(BaseModel):
    """沉降预测请求"""
    times: List[float] = Field(..., description="时间序列 (天)")
    settlements: List[float] = Field(..., description="沉降序列 (m)")
    method: str = Field("hyperbolic", description="预测方法: hyperbolic, exponential, asaoka")
    forecast_days: float = Field(365, description="预测天数")


class SettlementPredictionResponse(BaseModel):
    """沉降预测响应"""
    method: str
    predicted_final: float
    days_to_stable: float
    r_squared: float
    forecast_times: List[float]
    forecast_values: List[float]
    confidence_interval: List[float]


class StressCalculationRequest(BaseModel):
    """应力计算请求"""
    load_type: str = Field("point", description="荷载类型: point, line, uniform, circular")
    load_value: float = Field(..., description="荷载值 (kN 或 kN/m²)")
    x: float = Field(..., description="计算点X坐标 (m)")
    y: float = Field(..., description="计算点Y坐标 (m)")
    z: float = Field(..., description="计算点深度 (m)")
    load_x: float = Field(0, description="荷载X坐标 (m)")
    load_y: float = Field(0, description="荷载Y坐标 (m)")
    width: Optional[float] = Field(None, description="荷载宽度 (m)")
    length: Optional[float] = Field(None, description="荷载长度 (m)")
    radius: Optional[float] = Field(None, description="圆形荷载半径 (m)")


class StressCalculationResponse(BaseModel):
    """应力计算响应"""
    sigma_z: float = Field(..., description="竖向应力 (kPa)")
    sigma_x: Optional[float] = Field(None, description="水平应力X (kPa)")
    sigma_y: Optional[float] = Field(None, description="水平应力Y (kPa)")
    tau_xz: Optional[float] = Field(None, description="剪应力 (kPa)")


# ============== 统计相关 ==============

class ProjectStatistics(BaseModel):
    """项目统计"""
    total_monitoring_points: int
    active_monitoring_points: int
    total_measurements: int
    latest_measurement: Optional[datetime] = None
    active_warnings: int
    total_warnings: int
    overall_risk_level: Optional[str] = None


class SystemStatistics(BaseModel):
    """系统统计"""
    total_projects: int
    active_projects: int
    total_monitoring_points: int
    total_measurements: int
    active_warnings: int
    database_size: Optional[str] = None
    uptime: Optional[str] = None
