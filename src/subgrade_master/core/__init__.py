"""
SubgradeMaster 核心模块
=======================

该模块包含系统的核心计算引擎和基础设施：

组件:
    - ComputeEngine: 高性能计算引擎，支持CPU/GPU计算
    - Settings: 系统配置管理
    - ParallelExecutor: 并行计算执行器
    - GPUAccelerator: GPU加速器

功能特点:
    - 自动检测GPU可用性并选择最优计算后端
    - 支持NumPy/CuPy无缝切换
    - 基于Numba的JIT编译加速
    - 多进程并行计算支持
"""

from subgrade_master.core.engine import ComputeEngine
from subgrade_master.core.config import Settings, get_settings
from subgrade_master.core.parallel import ParallelExecutor
from subgrade_master.core.gpu_accelerator import GPUAccelerator
from subgrade_master.core.validators import DataValidator
from subgrade_master.core.constants import (
    GRAVITY,
    WATER_DENSITY,
    SOIL_CONSTANTS,
    SAFETY_FACTORS,
)

__all__ = [
    "ComputeEngine",
    "Settings",
    "get_settings",
    "ParallelExecutor",
    "GPUAccelerator",
    "DataValidator",
    "GRAVITY",
    "WATER_DENSITY",
    "SOIL_CONSTANTS",
    "SAFETY_FACTORS",
]
