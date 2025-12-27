"""
工程计算常数定义模块
====================

本模块定义了路基工程计算中常用的物理常数、土力学参数、
安全系数标准等。所有常数均采用国际单位制（SI）。

常数分类:
    - 基本物理常数（重力加速度、水密度等）
    - 土力学参数（典型土类参数范围）
    - 安全系数标准（中国规范/欧洲规范/美国规范）
    - 材料参数（混凝土、钢筋等）
    - 计算精度控制参数

参考规范:
    - JTG D30-2015 公路路基设计规范
    - JTG 3430-2020 公路土工试验规程
    - GB 50007-2011 建筑地基基础设计规范
    - EN 1997-1 Eurocode 7: Geotechnical design
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math

# =============================================================================
# 基本物理常数
# =============================================================================

# 重力加速度 (m/s²)
GRAVITY: float = 9.81

# 水的密度 (kg/m³)
WATER_DENSITY: float = 1000.0

# 水的重度 (kN/m³)
WATER_UNIT_WEIGHT: float = 9.81

# 标准大气压 (Pa)
ATMOSPHERIC_PRESSURE: float = 101325.0

# 绝对零度 (°C)
ABSOLUTE_ZERO: float = -273.15

# 圆周率（高精度）
PI: float = math.pi

# 自然常数
E: float = math.e


# =============================================================================
# 土力学基本参数范围
# =============================================================================

@dataclass(frozen=True)
class SoilParameter:
    """
    土力学参数数据类

    属性:
        name: 参数名称
        unit: 单位
        min_value: 最小值
        max_value: 最大值
        typical_value: 典型值
        description: 参数描述
    """
    name: str
    unit: str
    min_value: float
    max_value: float
    typical_value: float
    description: str


# 土类参数字典：存储各类土的典型物理力学参数
SOIL_CONSTANTS: Dict[str, Dict[str, SoilParameter]] = {
    # 砂土参数
    "sand": {
        "unit_weight": SoilParameter(
            name="重度",
            unit="kN/m³",
            min_value=16.0,
            max_value=20.0,
            typical_value=18.0,
            description="砂土天然重度范围"
        ),
        "friction_angle": SoilParameter(
            name="内摩擦角",
            unit="°",
            min_value=28.0,
            max_value=40.0,
            typical_value=33.0,
            description="砂土内摩擦角范围"
        ),
        "cohesion": SoilParameter(
            name="粘聚力",
            unit="kPa",
            min_value=0.0,
            max_value=5.0,
            typical_value=0.0,
            description="砂土粘聚力（通常为0）"
        ),
        "elastic_modulus": SoilParameter(
            name="弹性模量",
            unit="MPa",
            min_value=10.0,
            max_value=80.0,
            typical_value=30.0,
            description="砂土压缩模量范围"
        ),
        "poisson_ratio": SoilParameter(
            name="泊松比",
            unit="",
            min_value=0.25,
            max_value=0.35,
            typical_value=0.30,
            description="砂土泊松比范围"
        ),
        "permeability": SoilParameter(
            name="渗透系数",
            unit="m/s",
            min_value=1e-5,
            max_value=1e-2,
            typical_value=1e-4,
            description="砂土渗透系数范围"
        ),
    },

    # 粘土参数
    "clay": {
        "unit_weight": SoilParameter(
            name="重度",
            unit="kN/m³",
            min_value=15.0,
            max_value=21.0,
            typical_value=18.5,
            description="粘土天然重度范围"
        ),
        "friction_angle": SoilParameter(
            name="内摩擦角",
            unit="°",
            min_value=10.0,
            max_value=25.0,
            typical_value=18.0,
            description="粘土内摩擦角范围"
        ),
        "cohesion": SoilParameter(
            name="粘聚力",
            unit="kPa",
            min_value=10.0,
            max_value=100.0,
            typical_value=30.0,
            description="粘土粘聚力范围"
        ),
        "elastic_modulus": SoilParameter(
            name="弹性模量",
            unit="MPa",
            min_value=2.0,
            max_value=30.0,
            typical_value=8.0,
            description="粘土压缩模量范围"
        ),
        "poisson_ratio": SoilParameter(
            name="泊松比",
            unit="",
            min_value=0.30,
            max_value=0.45,
            typical_value=0.35,
            description="粘土泊松比范围"
        ),
        "permeability": SoilParameter(
            name="渗透系数",
            unit="m/s",
            min_value=1e-11,
            max_value=1e-7,
            typical_value=1e-9,
            description="粘土渗透系数范围"
        ),
        "compression_index": SoilParameter(
            name="压缩指数",
            unit="",
            min_value=0.1,
            max_value=0.8,
            typical_value=0.3,
            description="粘土压缩指数Cc范围"
        ),
        "swelling_index": SoilParameter(
            name="回弹指数",
            unit="",
            min_value=0.02,
            max_value=0.2,
            typical_value=0.05,
            description="粘土回弹指数Cs范围"
        ),
    },

    # 粉土参数
    "silt": {
        "unit_weight": SoilParameter(
            name="重度",
            unit="kN/m³",
            min_value=16.0,
            max_value=20.0,
            typical_value=18.0,
            description="粉土天然重度范围"
        ),
        "friction_angle": SoilParameter(
            name="内摩擦角",
            unit="°",
            min_value=20.0,
            max_value=32.0,
            typical_value=26.0,
            description="粉土内摩擦角范围"
        ),
        "cohesion": SoilParameter(
            name="粘聚力",
            unit="kPa",
            min_value=5.0,
            max_value=30.0,
            typical_value=15.0,
            description="粉土粘聚力范围"
        ),
        "elastic_modulus": SoilParameter(
            name="弹性模量",
            unit="MPa",
            min_value=5.0,
            max_value=40.0,
            typical_value=15.0,
            description="粉土压缩模量范围"
        ),
        "poisson_ratio": SoilParameter(
            name="泊松比",
            unit="",
            min_value=0.28,
            max_value=0.38,
            typical_value=0.32,
            description="粉土泊松比范围"
        ),
        "permeability": SoilParameter(
            name="渗透系数",
            unit="m/s",
            min_value=1e-8,
            max_value=1e-5,
            typical_value=1e-6,
            description="粉土渗透系数范围"
        ),
    },

    # 碎石土参数
    "gravel": {
        "unit_weight": SoilParameter(
            name="重度",
            unit="kN/m³",
            min_value=18.0,
            max_value=22.0,
            typical_value=20.0,
            description="碎石土天然重度范围"
        ),
        "friction_angle": SoilParameter(
            name="内摩擦角",
            unit="°",
            min_value=35.0,
            max_value=45.0,
            typical_value=40.0,
            description="碎石土内摩擦角范围"
        ),
        "cohesion": SoilParameter(
            name="粘聚力",
            unit="kPa",
            min_value=0.0,
            max_value=5.0,
            typical_value=0.0,
            description="碎石土粘聚力"
        ),
        "elastic_modulus": SoilParameter(
            name="弹性模量",
            unit="MPa",
            min_value=50.0,
            max_value=200.0,
            typical_value=100.0,
            description="碎石土压缩模量范围"
        ),
        "poisson_ratio": SoilParameter(
            name="泊松比",
            unit="",
            min_value=0.20,
            max_value=0.30,
            typical_value=0.25,
            description="碎石土泊松比范围"
        ),
        "permeability": SoilParameter(
            name="渗透系数",
            unit="m/s",
            min_value=1e-3,
            max_value=1e-1,
            typical_value=1e-2,
            description="碎石土渗透系数范围"
        ),
    },

    # 软土参数（软粘土/淤泥质土）
    "soft_soil": {
        "unit_weight": SoilParameter(
            name="重度",
            unit="kN/m³",
            min_value=14.0,
            max_value=18.0,
            typical_value=16.0,
            description="软土天然重度范围"
        ),
        "friction_angle": SoilParameter(
            name="内摩擦角",
            unit="°",
            min_value=5.0,
            max_value=15.0,
            typical_value=10.0,
            description="软土内摩擦角范围"
        ),
        "cohesion": SoilParameter(
            name="粘聚力",
            unit="kPa",
            min_value=5.0,
            max_value=25.0,
            typical_value=12.0,
            description="软土粘聚力范围"
        ),
        "elastic_modulus": SoilParameter(
            name="弹性模量",
            unit="MPa",
            min_value=1.0,
            max_value=5.0,
            typical_value=2.5,
            description="软土压缩模量范围"
        ),
        "poisson_ratio": SoilParameter(
            name="泊松比",
            unit="",
            min_value=0.35,
            max_value=0.48,
            typical_value=0.40,
            description="软土泊松比范围"
        ),
        "compression_index": SoilParameter(
            name="压缩指数",
            unit="",
            min_value=0.4,
            max_value=1.5,
            typical_value=0.8,
            description="软土压缩指数Cc范围"
        ),
        "water_content": SoilParameter(
            name="天然含水率",
            unit="%",
            min_value=40.0,
            max_value=100.0,
            typical_value=60.0,
            description="软土天然含水率范围"
        ),
    },
}


# =============================================================================
# 安全系数标准（按规范分类）
# =============================================================================

@dataclass(frozen=True)
class SafetyFactorStandard:
    """
    安全系数标准数据类

    属性:
        name: 规范名称
        bearing_capacity: 地基承载力安全系数
        slope_stability: 边坡稳定性安全系数
        settlement: 沉降控制安全系数
        foundation: 基础设计安全系数
    """
    name: str
    bearing_capacity: float
    slope_stability: float
    settlement: float
    foundation: float


# 各规范安全系数标准
SAFETY_FACTORS: Dict[str, SafetyFactorStandard] = {
    # 中国规范
    "china_jtg": SafetyFactorStandard(
        name="中国公路规范（JTG）",
        bearing_capacity=2.0,
        slope_stability=1.25,
        settlement=1.5,
        foundation=1.8
    ),
    "china_gb": SafetyFactorStandard(
        name="中国国家标准（GB）",
        bearing_capacity=2.0,
        slope_stability=1.30,
        settlement=1.5,
        foundation=2.0
    ),

    # 欧洲规范
    "eurocode": SafetyFactorStandard(
        name="欧洲规范（Eurocode 7）",
        bearing_capacity=1.4,
        slope_stability=1.25,
        settlement=1.3,
        foundation=1.5
    ),

    # 美国规范
    "aashto": SafetyFactorStandard(
        name="美国公路规范（AASHTO）",
        bearing_capacity=2.5,
        slope_stability=1.30,
        settlement=1.5,
        foundation=2.0
    ),
}


# =============================================================================
# 荷载参数
# =============================================================================

# 公路荷载标准（kN/m²）
HIGHWAY_LOADS: Dict[str, float] = {
    "light_traffic": 10.5,      # 轻型交通
    "medium_traffic": 12.5,     # 中型交通
    "heavy_traffic": 15.0,      # 重型交通
    "extra_heavy": 18.0,        # 特重交通
}

# 铁路荷载标准（kN/m）
RAILWAY_LOADS: Dict[str, float] = {
    "light_rail": 120.0,        # 轻轨
    "metro": 160.0,             # 地铁
    "passenger": 200.0,         # 客运专线
    "freight": 250.0,           # 货运铁路
    "heavy_haul": 300.0,        # 重载铁路
}

# 建筑活荷载标准（kN/m²）
BUILDING_LOADS: Dict[str, float] = {
    "residential": 2.0,         # 住宅
    "office": 2.5,              # 办公
    "commercial": 3.5,          # 商业
    "warehouse_light": 5.0,     # 轻型仓库
    "warehouse_heavy": 10.0,    # 重型仓库
    "industrial": 8.0,          # 工业厂房
}


# =============================================================================
# 材料参数
# =============================================================================

# 混凝土强度等级参数（MPa）
CONCRETE_GRADES: Dict[str, Dict[str, float]] = {
    "C15": {"fck": 10.0, "fcd": 7.2, "Ec": 22000.0},
    "C20": {"fck": 13.4, "fcd": 9.6, "Ec": 25500.0},
    "C25": {"fck": 16.7, "fcd": 11.9, "Ec": 28000.0},
    "C30": {"fck": 20.1, "fcd": 14.3, "Ec": 30000.0},
    "C35": {"fck": 23.4, "fcd": 16.7, "Ec": 31500.0},
    "C40": {"fck": 26.8, "fcd": 19.1, "Ec": 32500.0},
    "C45": {"fck": 29.6, "fcd": 21.1, "Ec": 33500.0},
    "C50": {"fck": 32.4, "fcd": 23.1, "Ec": 34500.0},
}

# 钢筋强度等级参数（MPa）
REBAR_GRADES: Dict[str, Dict[str, float]] = {
    "HPB300": {"fyk": 300.0, "fyd": 270.0, "Es": 210000.0},
    "HRB335": {"fyk": 335.0, "fyd": 300.0, "Es": 200000.0},
    "HRB400": {"fyk": 400.0, "fyd": 360.0, "Es": 200000.0},
    "HRB500": {"fyk": 500.0, "fyd": 435.0, "Es": 200000.0},
}


# =============================================================================
# 压实度标准
# =============================================================================

# 路基压实度要求（%）
COMPACTION_REQUIREMENTS: Dict[str, Dict[str, float]] = {
    # 高速公路
    "highway": {
        "surface_0_30cm": 96.0,     # 路床顶面以下0-30cm
        "surface_30_80cm": 96.0,    # 路床顶面以下30-80cm
        "below_80cm": 93.0,         # 路床顶面以下80cm以下
        "subgrade_fill": 93.0,      # 路堤填料
    },
    # 一级公路
    "class_1": {
        "surface_0_30cm": 96.0,
        "surface_30_80cm": 96.0,
        "below_80cm": 93.0,
        "subgrade_fill": 93.0,
    },
    # 二级公路
    "class_2": {
        "surface_0_30cm": 95.0,
        "surface_30_80cm": 95.0,
        "below_80cm": 92.0,
        "subgrade_fill": 92.0,
    },
    # 三级及以下公路
    "class_3_and_below": {
        "surface_0_30cm": 94.0,
        "surface_30_80cm": 94.0,
        "below_80cm": 90.0,
        "subgrade_fill": 90.0,
    },
}


# =============================================================================
# 沉降控制标准
# =============================================================================

# 路基工后沉降允许值（m）
SETTLEMENT_LIMITS: Dict[str, Dict[str, float]] = {
    # 高速公路
    "highway": {
        "general_section": 0.30,        # 一般路段
        "bridge_approach": 0.10,        # 桥台过渡段
        "culvert_section": 0.20,        # 涵洞路段
        "differential": 0.005,          # 差异沉降率（m/m）
    },
    # 一级公路
    "class_1": {
        "general_section": 0.30,
        "bridge_approach": 0.10,
        "culvert_section": 0.20,
        "differential": 0.005,
    },
    # 铁路客运专线
    "railway_passenger": {
        "general_section": 0.015,
        "bridge_approach": 0.005,
        "tunnel_transition": 0.005,
        "differential": 0.002,
    },
    # 普速铁路
    "railway_general": {
        "general_section": 0.10,
        "bridge_approach": 0.03,
        "tunnel_transition": 0.03,
        "differential": 0.003,
    },
}


# =============================================================================
# 计算精度控制参数
# =============================================================================

# 迭代收敛容差
CONVERGENCE_TOLERANCES: Dict[str, float] = {
    "displacement": 1e-6,       # 位移收敛容差（m）
    "stress": 1e-3,             # 应力收敛容差（kPa）
    "force": 1e-3,              # 力收敛容差（kN）
    "relative": 1e-8,           # 相对误差容差
    "absolute": 1e-10,          # 绝对误差容差
}

# 最大迭代次数
MAX_ITERATIONS: Dict[str, int] = {
    "nonlinear": 100,           # 非线性分析
    "consolidation": 1000,      # 固结分析
    "settlement": 500,          # 沉降计算
    "stability": 200,           # 稳定性分析
}

# 数值积分点数
INTEGRATION_POINTS: Dict[str, int] = {
    "gauss_1d": 3,              # 一维高斯积分点数
    "gauss_2d": 4,              # 二维高斯积分点数（每方向）
    "gauss_3d": 2,              # 三维高斯积分点数（每方向）
}


# =============================================================================
# 预警阈值
# =============================================================================

# 风险预警等级阈值
RISK_THRESHOLDS: Dict[str, Dict[str, float]] = {
    # 沉降预警阈值（m）
    "settlement": {
        "normal": 0.0,          # 正常
        "attention": 0.02,      # 关注
        "warning": 0.05,        # 预警
        "alarm": 0.10,          # 警报
        "critical": 0.20,       # 危险
    },
    # 位移预警阈值（m）
    "displacement": {
        "normal": 0.0,
        "attention": 0.01,
        "warning": 0.03,
        "alarm": 0.05,
        "critical": 0.10,
    },
    # 沉降速率预警阈值（mm/d）
    "settlement_rate": {
        "normal": 0.0,
        "attention": 1.0,
        "warning": 3.0,
        "alarm": 5.0,
        "critical": 10.0,
    },
    # 安全系数预警阈值
    "safety_factor": {
        "critical": 1.0,        # 临界
        "alarm": 1.05,          # 警报
        "warning": 1.15,        # 预警
        "attention": 1.25,      # 关注
        "normal": 1.30,         # 正常
    },
}


# =============================================================================
# 单位换算系数
# =============================================================================

UNIT_CONVERSIONS: Dict[str, float] = {
    # 长度
    "m_to_mm": 1000.0,
    "m_to_cm": 100.0,
    "m_to_km": 0.001,
    "ft_to_m": 0.3048,
    "in_to_m": 0.0254,

    # 面积
    "m2_to_cm2": 10000.0,
    "m2_to_mm2": 1e6,

    # 体积
    "m3_to_cm3": 1e6,
    "m3_to_L": 1000.0,

    # 力
    "kN_to_N": 1000.0,
    "kN_to_MN": 0.001,
    "kgf_to_N": 9.81,
    "lbf_to_N": 4.448,

    # 应力/压力
    "kPa_to_Pa": 1000.0,
    "MPa_to_kPa": 1000.0,
    "MPa_to_Pa": 1e6,
    "bar_to_kPa": 100.0,
    "psi_to_kPa": 6.895,

    # 质量
    "kg_to_g": 1000.0,
    "kg_to_t": 0.001,
    "lb_to_kg": 0.4536,
}
