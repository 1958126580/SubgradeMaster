"""
SubgradeMaster - 路基工程全生命周期管理系统
============================================

SubgradeMaster 是一个综合性的路基工程管理工具，提供以下核心功能：

模块组成:
    - soil_analysis: 土工试验分析模块，支持多种土力学参数计算
    - load_calculation: 荷载计算模块，支持多种荷载类型和组合
    - settlement_prediction: 沉降预测模块，基于多种理论模型
    - construction_monitoring: 施工监测模块，提供实时数据反馈
    - risk_warning: 风险预警系统，智能识别工程风险

技术特点:
    - 支持GPU加速计算（通过CuPy/Numba）
    - 多核并行计算优化
    - 实时数据处理和可视化
    - RESTful API接口
    - 完善的数据持久化

版本: 1.0.0
作者: SubgradeMaster Team
许可: MIT License
"""

__version__ = "1.0.0"
__author__ = "SubgradeMaster Team"
__license__ = "MIT"

# 导入核心模块
from subgrade_master.core.engine import ComputeEngine
from subgrade_master.core.config import Settings, get_settings

# 导入功能模块
from subgrade_master.modules.soil_analysis import SoilAnalyzer
from subgrade_master.modules.load_calculation import LoadCalculator
from subgrade_master.modules.settlement_prediction import SettlementPredictor
from subgrade_master.modules.construction_monitoring import ConstructionMonitor
from subgrade_master.modules.risk_warning import RiskWarningManager

__all__ = [
    # 版本信息
    "__version__",
    "__author__",
    "__license__",
    # 核心组件
    "ComputeEngine",
    "Settings",
    "get_settings",
    # 功能模块
    "SoilAnalyzer",
    "LoadCalculator",
    "SettlementPredictor",
    "ConstructionMonitor",
    "RiskWarningManager",
]
