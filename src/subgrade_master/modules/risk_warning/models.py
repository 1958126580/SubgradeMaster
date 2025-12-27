"""
风险预警数据模型
================

本模块定义风险评估和预警的数据模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class RiskLevel(Enum):
    """
    风险等级枚举

    等级:
        SAFE: 安全（绿色）
        ATTENTION: 关注（蓝色）
        WARNING: 预警（黄色）
        ALARM: 警报（橙色）
        CRITICAL: 危急（红色）
    """
    SAFE = "safe"
    ATTENTION = "attention"
    WARNING = "warning"
    ALARM = "alarm"
    CRITICAL = "critical"


class RiskCategory(Enum):
    """
    风险类别枚举

    类别:
        SETTLEMENT: 沉降风险
        STABILITY: 稳定性风险
        DEFORMATION: 变形风险
        GROUNDWATER: 地下水风险
        CONSTRUCTION: 施工风险
        GEOLOGICAL: 地质风险
        ENVIRONMENTAL: 环境风险
    """
    SETTLEMENT = "settlement"
    STABILITY = "stability"
    DEFORMATION = "deformation"
    GROUNDWATER = "groundwater"
    CONSTRUCTION = "construction"
    GEOLOGICAL = "geological"
    ENVIRONMENTAL = "environmental"


class NotificationType(Enum):
    """
    通知类型枚举

    类型:
        EMAIL: 邮件通知
        SMS: 短信通知
        PUSH: 推送通知
        WEBHOOK: Webhook回调
        DATABASE: 数据库记录
    """
    EMAIL = "email"
    SMS = "sms"
    PUSH = "push"
    WEBHOOK = "webhook"
    DATABASE = "database"


@dataclass
class RiskIndicator:
    """
    风险指标

    属性:
        name: 指标名称
        category: 风险类别
        current_value: 当前值
        threshold_attention: 关注阈值
        threshold_warning: 预警阈值
        threshold_alarm: 警报阈值
        threshold_critical: 危急阈值
        unit: 单位
        description: 描述
    """
    name: str
    category: RiskCategory
    current_value: float
    threshold_attention: float
    threshold_warning: float
    threshold_alarm: float
    threshold_critical: float
    unit: str = ""
    description: str = ""

    def get_level(self) -> RiskLevel:
        """
        根据当前值获取风险等级

        返回:
            RiskLevel: 风险等级
        """
        value = abs(self.current_value)

        if value >= self.threshold_critical:
            return RiskLevel.CRITICAL
        elif value >= self.threshold_alarm:
            return RiskLevel.ALARM
        elif value >= self.threshold_warning:
            return RiskLevel.WARNING
        elif value >= self.threshold_attention:
            return RiskLevel.ATTENTION
        else:
            return RiskLevel.SAFE

    def get_utilization(self) -> float:
        """
        获取阈值利用率（百分比）

        返回:
            利用率 (0-100+)
        """
        if self.threshold_warning == 0:
            return 0.0
        return abs(self.current_value) / self.threshold_warning * 100


@dataclass
class RiskFactor:
    """
    风险因素

    属性:
        factor_id: 因素编号
        name: 因素名称
        category: 风险类别
        weight: 权重 (0-1)
        score: 风险评分 (0-100)
        description: 描述
        mitigation: 缓解措施
    """
    factor_id: str
    name: str
    category: RiskCategory
    weight: float = 1.0
    score: float = 0.0
    description: str = ""
    mitigation: str = ""

    def weighted_score(self) -> float:
        """计算加权风险分数"""
        return self.weight * self.score


@dataclass
class RiskAssessment:
    """
    风险评估结果

    属性:
        assessment_id: 评估编号
        timestamp: 评估时间
        overall_level: 总体风险等级
        overall_score: 总体风险评分
        indicators: 风险指标列表
        factors: 风险因素列表
        recommendations: 建议措施
        notes: 备注
    """
    assessment_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    overall_level: RiskLevel = RiskLevel.SAFE
    overall_score: float = 0.0
    indicators: List[RiskIndicator] = field(default_factory=list)
    factors: List[RiskFactor] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    notes: str = ""

    def get_category_scores(self) -> Dict[RiskCategory, float]:
        """
        获取各类别风险评分

        返回:
            类别到评分的字典
        """
        scores: Dict[RiskCategory, List[float]] = {}

        for factor in self.factors:
            if factor.category not in scores:
                scores[factor.category] = []
            scores[factor.category].append(factor.weighted_score())

        return {
            category: sum(s) / len(s) if s else 0.0
            for category, s in scores.items()
        }

    def get_critical_factors(self, threshold: float = 70.0) -> List[RiskFactor]:
        """
        获取关键风险因素

        参数:
            threshold: 评分阈值

        返回:
            高于阈值的风险因素列表
        """
        return [f for f in self.factors if f.score >= threshold]


@dataclass
class WarningEvent:
    """
    预警事件

    属性:
        event_id: 事件编号
        timestamp: 发生时间
        level: 风险等级
        category: 风险类别
        source: 来源（监测点编号等）
        message: 预警消息
        current_value: 当前值
        threshold: 触发阈值
        acknowledged: 是否已确认
        acknowledged_by: 确认人
        acknowledged_at: 确认时间
        resolved: 是否已解决
        resolved_at: 解决时间
        notes: 备注
    """
    event_id: str
    timestamp: datetime
    level: RiskLevel
    category: RiskCategory
    source: str
    message: str
    current_value: float = 0.0
    threshold: float = 0.0
    acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    resolved: bool = False
    resolved_at: Optional[datetime] = None
    notes: str = ""

    def acknowledge(self, user: str) -> None:
        """
        确认预警

        参数:
            user: 确认人
        """
        self.acknowledged = True
        self.acknowledged_by = user
        self.acknowledged_at = datetime.now()

    def resolve(self) -> None:
        """解决预警"""
        self.resolved = True
        self.resolved_at = datetime.now()


@dataclass
class NotificationConfig:
    """
    通知配置

    属性:
        notification_type: 通知类型
        enabled: 是否启用
        min_level: 最低触发等级
        recipients: 接收者列表
        template: 消息模板
        cooldown: 冷却时间（秒）
        extra_config: 额外配置
    """
    notification_type: NotificationType
    enabled: bool = True
    min_level: RiskLevel = RiskLevel.WARNING
    recipients: List[str] = field(default_factory=list)
    template: str = ""
    cooldown: float = 300.0  # 5分钟
    extra_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NotificationRecord:
    """
    通知记录

    属性:
        record_id: 记录编号
        event_id: 关联事件编号
        notification_type: 通知类型
        recipient: 接收者
        message: 消息内容
        sent_at: 发送时间
        success: 是否成功
        error_message: 错误消息
    """
    record_id: str
    event_id: str
    notification_type: NotificationType
    recipient: str
    message: str
    sent_at: datetime = field(default_factory=datetime.now)
    success: bool = True
    error_message: str = ""


@dataclass
class RiskThresholdConfig:
    """
    风险阈值配置

    属性:
        category: 风险类别
        indicator_name: 指标名称
        attention: 关注阈值
        warning: 预警阈值
        alarm: 警报阈值
        critical: 危急阈值
        unit: 单位
    """
    category: RiskCategory
    indicator_name: str
    attention: float
    warning: float
    alarm: float
    critical: float
    unit: str = ""

    def to_indicator(self, current_value: float) -> RiskIndicator:
        """
        创建风险指标

        参数:
            current_value: 当前值

        返回:
            RiskIndicator: 风险指标对象
        """
        return RiskIndicator(
            name=self.indicator_name,
            category=self.category,
            current_value=current_value,
            threshold_attention=self.attention,
            threshold_warning=self.warning,
            threshold_alarm=self.alarm,
            threshold_critical=self.critical,
            unit=self.unit
        )


# 预定义阈值配置（符合中国规范）
DEFAULT_THRESHOLDS = {
    # 沉降阈值 (mm)
    "settlement_cumulative": RiskThresholdConfig(
        category=RiskCategory.SETTLEMENT,
        indicator_name="累计沉降",
        attention=20.0,
        warning=30.0,
        alarm=50.0,
        critical=80.0,
        unit="mm"
    ),
    "settlement_rate": RiskThresholdConfig(
        category=RiskCategory.SETTLEMENT,
        indicator_name="沉降速率",
        attention=1.0,
        warning=2.0,
        alarm=5.0,
        critical=10.0,
        unit="mm/d"
    ),
    # 水平位移阈值 (mm)
    "horizontal_displacement": RiskThresholdConfig(
        category=RiskCategory.DEFORMATION,
        indicator_name="水平位移",
        attention=10.0,
        warning=20.0,
        alarm=30.0,
        critical=50.0,
        unit="mm"
    ),
    # 深层位移阈值 (mm)
    "deep_displacement": RiskThresholdConfig(
        category=RiskCategory.DEFORMATION,
        indicator_name="深层位移",
        attention=15.0,
        warning=25.0,
        alarm=40.0,
        critical=60.0,
        unit="mm"
    ),
    # 孔隙水压力阈值 (kPa)
    "pore_pressure": RiskThresholdConfig(
        category=RiskCategory.GROUNDWATER,
        indicator_name="孔隙水压力",
        attention=50.0,
        warning=80.0,
        alarm=100.0,
        critical=150.0,
        unit="kPa"
    ),
    # 边坡稳定性安全系数
    "slope_safety_factor": RiskThresholdConfig(
        category=RiskCategory.STABILITY,
        indicator_name="边坡安全系数",
        attention=1.5,  # 注意：这里是下限阈值
        warning=1.3,
        alarm=1.15,
        critical=1.05,
        unit=""
    ),
    # 地基承载力利用率 (%)
    "bearing_utilization": RiskThresholdConfig(
        category=RiskCategory.STABILITY,
        indicator_name="承载力利用率",
        attention=70.0,
        warning=80.0,
        alarm=90.0,
        critical=100.0,
        unit="%"
    ),
}


@dataclass
class RiskMatrix:
    """
    风险矩阵

    用于评估风险等级的矩阵，基于可能性和影响程度。

    属性:
        probability_levels: 可能性等级
        impact_levels: 影响程度等级
        matrix: 风险矩阵
    """
    probability_levels: List[str] = field(default_factory=lambda: [
        "极低", "低", "中", "高", "极高"
    ])
    impact_levels: List[str] = field(default_factory=lambda: [
        "轻微", "较小", "中等", "严重", "灾难性"
    ])
    matrix: List[List[RiskLevel]] = field(default_factory=lambda: [
        # 极低可能性
        [RiskLevel.SAFE, RiskLevel.SAFE, RiskLevel.ATTENTION, RiskLevel.ATTENTION, RiskLevel.WARNING],
        # 低可能性
        [RiskLevel.SAFE, RiskLevel.ATTENTION, RiskLevel.ATTENTION, RiskLevel.WARNING, RiskLevel.WARNING],
        # 中可能性
        [RiskLevel.ATTENTION, RiskLevel.ATTENTION, RiskLevel.WARNING, RiskLevel.WARNING, RiskLevel.ALARM],
        # 高可能性
        [RiskLevel.ATTENTION, RiskLevel.WARNING, RiskLevel.WARNING, RiskLevel.ALARM, RiskLevel.CRITICAL],
        # 极高可能性
        [RiskLevel.WARNING, RiskLevel.WARNING, RiskLevel.ALARM, RiskLevel.CRITICAL, RiskLevel.CRITICAL],
    ])

    def evaluate(self, probability: int, impact: int) -> RiskLevel:
        """
        评估风险等级

        参数:
            probability: 可能性等级索引 (0-4)
            impact: 影响程度等级索引 (0-4)

        返回:
            RiskLevel: 风险等级
        """
        probability = max(0, min(4, probability))
        impact = max(0, min(4, impact))
        return self.matrix[probability][impact]
