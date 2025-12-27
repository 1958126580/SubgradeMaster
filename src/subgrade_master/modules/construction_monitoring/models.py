"""
施工监测数据模型
================

本模块定义施工监测相关的数据模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field
import numpy as np


class MonitoringType(str, Enum):
    """监测类型枚举"""
    SETTLEMENT = "settlement"           # 沉降监测
    HORIZONTAL_DISP = "horizontal"      # 水平位移
    DEEP_DISP = "deep_displacement"     # 深层位移
    PORE_PRESSURE = "pore_pressure"     # 孔隙水压力
    LAYER_SETTLEMENT = "layer_settle"   # 分层沉降
    STRESS = "stress"                   # 应力监测
    TEMPERATURE = "temperature"         # 温度监测


class AlertLevel(str, Enum):
    """预警级别"""
    NORMAL = "normal"       # 正常
    ATTENTION = "attention" # 关注
    WARNING = "warning"     # 预警
    ALARM = "alarm"         # 警报
    CRITICAL = "critical"   # 危险


class MonitoringPoint(BaseModel):
    """
    监测点模型

    属性:
        point_id: 监测点编号
        name: 监测点名称
        type: 监测类型
        x: X坐标 (m)
        y: Y坐标 (m)
        z: 高程 (m)
        mileage: 里程
        description: 描述
        install_date: 安装日期
        thresholds: 预警阈值
        is_active: 是否启用
    """
    point_id: str = Field(description="监测点编号")
    name: str = Field(default="", description="监测点名称")
    type: MonitoringType = Field(default=MonitoringType.SETTLEMENT, description="监测类型")
    x: float = Field(default=0.0, description="X坐标 (m)")
    y: float = Field(default=0.0, description="Y坐标 (m)")
    z: float = Field(default=0.0, description="高程 (m)")
    mileage: Optional[str] = Field(default=None, description="里程")
    description: str = Field(default="", description="描述")
    install_date: Optional[datetime] = Field(default=None, description="安装日期")
    thresholds: Dict[AlertLevel, float] = Field(default_factory=dict, description="预警阈值")
    is_active: bool = Field(default=True, description="是否启用")

    def get_threshold(self, level: AlertLevel) -> Optional[float]:
        """获取指定级别的阈值"""
        return self.thresholds.get(level)


class MeasurementData(BaseModel):
    """
    测量数据模型

    属性:
        point_id: 监测点编号
        timestamp: 测量时间
        value: 测量值
        cumulative: 累计值
        rate: 变化速率
        temperature: 温度修正值
        quality: 数据质量标志
        operator: 操作人员
        notes: 备注
    """
    point_id: str = Field(description="监测点编号")
    timestamp: datetime = Field(default_factory=datetime.now, description="测量时间")
    value: float = Field(description="测量值")
    cumulative: Optional[float] = Field(default=None, description="累计值")
    rate: Optional[float] = Field(default=None, description="变化速率")
    temperature: Optional[float] = Field(default=None, description="温度")
    quality: int = Field(default=1, ge=0, le=5, description="数据质量 (0-5)")
    operator: Optional[str] = Field(default=None, description="操作人员")
    notes: str = Field(default="", description="备注")


class MonitoringSession(BaseModel):
    """
    监测期次模型

    属性:
        session_id: 期次编号
        start_time: 开始时间
        end_time: 结束时间
        points: 监测点列表
        measurements: 测量数据列表
        weather: 天气条件
        notes: 备注
    """
    session_id: str = Field(description="期次编号")
    start_time: datetime = Field(default_factory=datetime.now, description="开始时间")
    end_time: Optional[datetime] = Field(default=None, description="结束时间")
    points: List[str] = Field(default_factory=list, description="监测点编号列表")
    measurements: List[MeasurementData] = Field(default_factory=list, description="测量数据列表")
    weather: str = Field(default="", description="天气条件")
    notes: str = Field(default="", description="备注")

    def add_measurement(self, data: MeasurementData) -> None:
        """添加测量数据"""
        self.measurements.append(data)
        if data.point_id not in self.points:
            self.points.append(data.point_id)


@dataclass
class TrendResult:
    """
    趋势分析结果

    属性:
        point_id: 监测点编号
        slope: 变化速率斜率
        intercept: 截距
        r_squared: 决定系数
        predicted_final: 预测最终值
        days_to_stable: 预计稳定天数
        trend_type: 趋势类型
    """
    point_id: str
    slope: float
    intercept: float
    r_squared: float
    predicted_final: float
    days_to_stable: float
    trend_type: str = "linear"


@dataclass
class AlertInfo:
    """
    预警信息

    属性:
        point_id: 监测点编号
        level: 预警级别
        current_value: 当前值
        threshold: 阈值
        message: 预警消息
        timestamp: 时间
        acknowledged: 是否已确认
    """
    point_id: str
    level: AlertLevel
    current_value: float
    threshold: float
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    acknowledged: bool = False


@dataclass
class MonitoringSummary:
    """
    监测汇总

    属性:
        total_points: 总监测点数
        active_points: 活动监测点数
        total_measurements: 总测量次数
        latest_session: 最新期次
        alerts: 当前预警列表
        statistics: 统计信息
    """
    total_points: int
    active_points: int
    total_measurements: int
    latest_session: Optional[str] = None
    alerts: List[AlertInfo] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
