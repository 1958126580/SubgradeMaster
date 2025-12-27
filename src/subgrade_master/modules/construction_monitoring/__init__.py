"""
施工监测模块
============

本模块提供施工过程中的实时监测功能，包括数据采集、趋势分析、
异常检测和预警通知。

监测类型:
    1. 沉降监测
    2. 水平位移监测
    3. 深层位移监测
    4. 孔隙水压力监测
    5. 分层沉降监测

主要功能:
    - 实时数据采集
    - 数据处理与分析
    - 趋势预测
    - 异常检测
    - 预警判断

主要组件:
    - DataCollector: 数据采集器
    - TrendAnalyzer: 趋势分析器
    - ConstructionMonitor: 施工监测控制器
    - RealTimeMonitor: 实时监测控制器

数据模型:
    - MonitoringPoint: 监测点
    - MeasurementData: 测量数据
    - MonitoringSession: 监测期次
    - TrendResult: 趋势分析结果
    - AlertInfo: 预警信息

使用示例:
    >>> from subgrade_master.modules.construction_monitoring import (
    ...     ConstructionMonitor,
    ...     MonitoringPoint,
    ...     MonitoringType,
    ...     AlertLevel,
    ... )
    >>>
    >>> # 创建监测控制器
    >>> monitor = ConstructionMonitor()
    >>>
    >>> # 添加监测点
    >>> point = MonitoringPoint(
    ...     point_id="JC-01",
    ...     name="沉降监测点1",
    ...     monitoring_type=MonitoringType.SETTLEMENT,
    ...     x=100.0, y=50.0, z=0.0
    ... )
    >>> monitor.add_point(point)
    >>>
    >>> # 启动监测
    >>> monitor.start()
    >>>
    >>> # 记录数据
    >>> monitor.record_data("JC-01", -0.005)
    >>>
    >>> # 分析趋势
    >>> trend = monitor.analyze_point("JC-01")
    >>>
    >>> # 生成报告
    >>> report = monitor.generate_report()
"""

from subgrade_master.modules.construction_monitoring.models import (
    MonitoringType,
    AlertLevel,
    MonitoringPoint,
    MeasurementData,
    MonitoringSession,
    TrendResult,
    AlertInfo,
    MonitoringSummary,
)

from subgrade_master.modules.construction_monitoring.collector import DataCollector

from subgrade_master.modules.construction_monitoring.analyzer import TrendAnalyzer

from subgrade_master.modules.construction_monitoring.monitor import (
    MonitoringState,
    MonitoringConfig,
    PointStatus,
    ConstructionMonitor,
    RealTimeMonitor,
)

__all__ = [
    # 枚举类型
    "MonitoringType",
    "AlertLevel",
    "MonitoringState",
    # 数据模型
    "MonitoringPoint",
    "MeasurementData",
    "MonitoringSession",
    "TrendResult",
    "AlertInfo",
    "MonitoringSummary",
    # 配置
    "MonitoringConfig",
    "PointStatus",
    # 功能类
    "DataCollector",
    "TrendAnalyzer",
    "ConstructionMonitor",
    "RealTimeMonitor",
]
