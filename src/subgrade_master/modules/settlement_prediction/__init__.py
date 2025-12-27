"""
沉降预测模块
============

本模块提供路基沉降预测功能，基于多种理论模型和经验方法。

沉降类型:
    1. 瞬时沉降（弹性沉降）
    2. 主固结沉降
    3. 次固结沉降（蠕变沉降）

计算方法:
    1. 分层总和法
    2. 应力面积法
    3. Terzaghi一维固结理论
    4. Biot三维固结理论
    5. 双曲线法（沉降预测）
    6. 指数曲线法
    7. Asaoka法

参考规范:
    - JTG D30-2015 公路路基设计规范
    - TB 10001-2016 铁路路基设计规范
    - JGJ 79-2012 建筑地基处理技术规范

核心类:
    - SettlementPredictor: 沉降预测器主类
    - ConsolidationAnalyzer: 固结分析器
    - SettlementMonitor: 沉降监测分析
"""

from subgrade_master.modules.settlement_prediction.predictor import SettlementPredictor
from subgrade_master.modules.settlement_prediction.consolidation import ConsolidationAnalyzer
from subgrade_master.modules.settlement_prediction.models import (
    SoilLayer,
    SettlementResult,
    ConsolidationResult,
    TimeSettlementData,
)

__all__ = [
    "SettlementPredictor",
    "ConsolidationAnalyzer",
    "SoilLayer",
    "SettlementResult",
    "ConsolidationResult",
    "TimeSettlementData",
]
