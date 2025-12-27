"""
SubgradeMaster 功能模块包
=========================

本包包含SubgradeMaster的四大核心功能模块：

模块列表:
    - soil_analysis: 土工试验分析模块
        * 土体物理参数测试
        * 土力学参数计算
        * 颗粒级配分析
        * 压实度检测

    - load_calculation: 荷载计算模块
        * 恒载/活载计算
        * 荷载组合
        * 附加应力分布
        * 承载力验算

    - settlement_prediction: 沉降预测模块
        * 瞬时沉降计算
        * 固结沉降分析
        * 次固结沉降
        * 沉降时程预测

    - construction_monitoring: 施工监测模块
        * 实时数据采集
        * 沉降/位移监测
        * 数据可视化
        * 预警阈值管理

    - risk_warning: 风险预警模块
        * 多维度风险评估
        * 自动预警触发
        * 多渠道通知推送
        * 预警历史管理

各模块设计遵循以下原则:
    1. 高精度数值计算
    2. GPU加速支持
    3. 并行计算优化
    4. 完善的数据验证
    5. 详细的中文注释
"""

from subgrade_master.modules.soil_analysis import SoilAnalyzer
from subgrade_master.modules.load_calculation import LoadCalculator
from subgrade_master.modules.settlement_prediction import SettlementPredictor
from subgrade_master.modules.construction_monitoring import ConstructionMonitor
from subgrade_master.modules.risk_warning import RiskWarningManager

__all__ = [
    "SoilAnalyzer",
    "LoadCalculator",
    "SettlementPredictor",
    "ConstructionMonitor",
    "RiskWarningManager",
]
