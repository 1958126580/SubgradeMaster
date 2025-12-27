"""
风险预警模块
============

本模块提供路基工程风险评估和预警功能，包括多维度风险评估、
预警触发、通知管理等功能。

风险等级:
    - SAFE: 安全（绿色）
    - ATTENTION: 关注（蓝色）
    - WARNING: 预警（黄色）
    - ALARM: 警报（橙色）
    - CRITICAL: 危急（红色）

风险类别:
    - SETTLEMENT: 沉降风险
    - STABILITY: 稳定性风险
    - DEFORMATION: 变形风险
    - GROUNDWATER: 地下水风险
    - CONSTRUCTION: 施工风险
    - GEOLOGICAL: 地质风险
    - ENVIRONMENTAL: 环境风险

主要组件:
    - RiskEvaluator: 风险评估器
    - NotificationManager: 通知管理器
    - RiskWarningManager: 风险预警管理器

使用示例:
    >>> from subgrade_master.modules.risk_warning import (
    ...     RiskWarningManager,
    ...     RiskLevel,
    ...     RiskCategory,
    ... )
    >>>
    >>> # 创建预警管理器
    >>> manager = RiskWarningManager()
    >>>
    >>> # 配置邮件通知
    >>> manager.notifier.configure_email(
    ...     smtp_host="smtp.example.com",
    ...     sender="alert@example.com",
    ...     recipients=["admin@example.com"],
    ...     min_level=RiskLevel.WARNING
    ... )
    >>>
    >>> # 启动预警系统
    >>> manager.start()
    >>>
    >>> # 执行风险评估
    >>> data = {
    ...     "settlement_cumulative": 35.0,  # mm
    ...     "settlement_rate": 1.5,  # mm/d
    ...     "pore_pressure": 80.0,  # kPa
    ... }
    >>> assessment = manager.evaluate(data)
    >>>
    >>> # 获取活跃预警
    >>> warnings = manager.get_active_warnings()
    >>>
    >>> # 生成报告
    >>> report = manager.generate_report()
"""

from subgrade_master.modules.risk_warning.models import (
    RiskLevel,
    RiskCategory,
    NotificationType,
    RiskIndicator,
    RiskFactor,
    RiskAssessment,
    WarningEvent,
    NotificationConfig,
    NotificationRecord,
    RiskThresholdConfig,
    RiskMatrix,
    DEFAULT_THRESHOLDS,
)

from subgrade_master.modules.risk_warning.evaluator import (
    EvaluatorConfig,
    RiskEvaluator,
)

from subgrade_master.modules.risk_warning.notification import (
    NotificationChannel,
    EmailChannel,
    WebhookChannel,
    DatabaseChannel,
    CallbackChannel,
    NotificationManager,
)

from subgrade_master.modules.risk_warning.manager import (
    WarningConfig,
    RiskWarningManager,
)

__all__ = [
    # 枚举类型
    "RiskLevel",
    "RiskCategory",
    "NotificationType",
    # 数据模型
    "RiskIndicator",
    "RiskFactor",
    "RiskAssessment",
    "WarningEvent",
    "NotificationConfig",
    "NotificationRecord",
    "RiskThresholdConfig",
    "RiskMatrix",
    "DEFAULT_THRESHOLDS",
    # 配置
    "EvaluatorConfig",
    "WarningConfig",
    # 评估器
    "RiskEvaluator",
    # 通知渠道
    "NotificationChannel",
    "EmailChannel",
    "WebhookChannel",
    "DatabaseChannel",
    "CallbackChannel",
    "NotificationManager",
    # 管理器
    "RiskWarningManager",
]
