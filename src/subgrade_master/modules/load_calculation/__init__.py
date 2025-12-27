"""
荷载计算模块
============

本模块提供路基工程荷载计算功能，包括：

1. 恒载计算:
    - 路面结构自重
    - 路基填料自重
    - 附属结构荷载

2. 活载计算:
    - 公路车辆荷载
    - 铁路列车荷载
    - 人群荷载

3. 附加应力计算:
    - Boussinesq解
    - 分布荷载应力
    - 多荷载叠加

4. 荷载组合:
    - 基本组合
    - 标准组合
    - 准永久组合

5. 动力荷载:
    - 冲击系数
    - 动力放大系数
    - 振动荷载

参考规范:
    - JTG D30-2015 公路路基设计规范
    - JTG D60-2015 公路桥涵设计通用规范
    - TB 10001-2016 铁路路基设计规范

核心类:
    - LoadCalculator: 荷载计算器主类
    - StressCalculator: 应力计算器
    - LoadCombiner: 荷载组合器
"""

from subgrade_master.modules.load_calculation.calculator import LoadCalculator
from subgrade_master.modules.load_calculation.stress import StressCalculator
from subgrade_master.modules.load_calculation.combination import LoadCombiner
from subgrade_master.modules.load_calculation.models import (
    LoadType,
    VehicleLoad,
    TrainLoad,
    DistributedLoad,
    PointLoad,
    LoadCase,
    LoadCombination,
    StressResult,
)

__all__ = [
    "LoadCalculator",
    "StressCalculator",
    "LoadCombiner",
    "LoadType",
    "VehicleLoad",
    "TrainLoad",
    "DistributedLoad",
    "PointLoad",
    "LoadCase",
    "LoadCombination",
    "StressResult",
]
