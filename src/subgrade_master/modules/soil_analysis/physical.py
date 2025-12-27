"""
土体物理性质分析模块
====================

本模块提供土体物理性质的计算和分析功能，包括：

1. 基本物理指标计算:
    - 含水率
    - 密度（天然密度、干密度、饱和密度）
    - 比重
    - 孔隙比、孔隙率
    - 饱和度

2. 界限含水率:
    - 液限
    - 塑限
    - 塑性指数
    - 液性指数

3. 颗粒分析:
    - 筛分分析
    - 比重计分析
    - 级配曲线
    - 特征粒径

4. 相关系数:
    - 压缩系数
    - 压实系数

参考规范:
    - JTG 3430-2020 公路土工试验规程
    - GB/T 50123-2019 土工试验方法标准
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import interpolate, optimize
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.constants import WATER_DENSITY, GRAVITY
from subgrade_master.modules.soil_analysis.models import (
    SoilSample,
    GrainSizeData,
)


@dataclass
class PhaseRelations:
    """
    土体三相关系计算结果

    属性:
        void_ratio: 孔隙比 e
        porosity: 孔隙率 n (%)
        saturation_degree: 饱和度 Sr (%)
        air_content: 含气量 (%)
        dry_density: 干密度 ρd (g/cm³)
        saturated_density: 饱和密度 ρsat (g/cm³)
        submerged_density: 浮密度 ρ' (g/cm³)
        dry_unit_weight: 干重度 γd (kN/m³)
        saturated_unit_weight: 饱和重度 γsat (kN/m³)
        submerged_unit_weight: 浮重度 γ' (kN/m³)
    """
    void_ratio: float
    porosity: float
    saturation_degree: float
    air_content: float
    dry_density: float
    saturated_density: float
    submerged_density: float
    dry_unit_weight: float
    saturated_unit_weight: float
    submerged_unit_weight: float


@dataclass
class AtterbergLimits:
    """
    阿太堡界限（界限含水率）结果

    属性:
        liquid_limit: 液限 wL (%)
        plastic_limit: 塑限 wP (%)
        plasticity_index: 塑性指数 Ip
        liquidity_index: 液性指数 IL
        consistency_index: 稠度指数 Ic
        activity: 活动度 A
    """
    liquid_limit: float
    plastic_limit: float
    plasticity_index: float
    liquidity_index: Optional[float] = None
    consistency_index: Optional[float] = None
    activity: Optional[float] = None


@dataclass
class GradationParameters:
    """
    颗粒级配参数

    属性:
        d10: 有效粒径 D10 (mm)
        d30: D30粒径 (mm)
        d50: 中值粒径 D50 (mm)
        d60: D60粒径 (mm)
        cu: 不均匀系数
        cc: 曲率系数
        is_well_graded: 是否为良好级配
        mean_grain_size: 平均粒径 (mm)
        std_grain_size: 粒径标准差
    """
    d10: Optional[float]
    d30: Optional[float]
    d50: Optional[float]
    d60: Optional[float]
    cu: Optional[float]
    cc: Optional[float]
    is_well_graded: bool
    mean_grain_size: Optional[float] = None
    std_grain_size: Optional[float] = None


class PhysicalProperties:
    """
    土体物理性质分析器

    提供土体物理性质的综合分析功能，支持批量计算和并行处理。

    属性:
        engine: 计算引擎

    方法:
        compute_phase_relations: 计算三相关系
        compute_atterberg_limits: 计算界限含水率
        analyze_grain_size: 分析颗粒级配
        compute_relative_density: 计算相对密度
        interpolate_liquid_limit: 液限插值（圆锥法）

    使用示例:
        >>> pp = PhysicalProperties()
        >>> relations = pp.compute_phase_relations(
        ...     water_content=25.0,
        ...     natural_density=1.85,
        ...     specific_gravity=2.70
        ... )
        >>> print(f"孔隙比: {relations.void_ratio:.3f}")
    """

    def __init__(self, engine: Optional[ComputeEngine] = None):
        """
        初始化物理性质分析器

        参数:
            engine: 计算引擎实例（可选）
        """
        self.engine = engine or get_compute_engine()
        logger.debug("物理性质分析器已初始化")

    def compute_phase_relations(
        self,
        water_content: float,
        natural_density: float,
        specific_gravity: float,
        water_density: float = 1.0
    ) -> PhaseRelations:
        """
        计算土体三相关系

        基于已知的含水率、天然密度和比重，计算所有三相关系指标。

        参数:
            water_content: 含水率 (%)
            natural_density: 天然密度 (g/cm³)
            specific_gravity: 土粒比重 Gs
            water_density: 水密度 (g/cm³)，默认1.0

        返回:
            PhaseRelations: 三相关系计算结果

        公式:
            干密度: ρd = ρ / (1 + w)
            孔隙比: e = Gs * ρw / ρd - 1
            孔隙率: n = e / (1 + e) * 100
            饱和度: Sr = w * Gs / e * 100
            饱和密度: ρsat = (Gs + e) / (1 + e) * ρw
            浮密度: ρ' = (Gs - 1) / (1 + e) * ρw
        """
        # 转换含水率为小数
        w = water_content / 100.0

        # 计算干密度
        dry_density = natural_density / (1 + w)

        # 计算孔隙比
        void_ratio = specific_gravity * water_density / dry_density - 1

        # 计算孔隙率 (%)
        porosity = void_ratio / (1 + void_ratio) * 100

        # 计算饱和度 (%)
        saturation_degree = w * specific_gravity / void_ratio * 100
        saturation_degree = min(saturation_degree, 100.0)  # 限制最大值

        # 计算含气量 (%)
        air_content = 100 - saturation_degree

        # 计算饱和密度
        saturated_density = (specific_gravity + void_ratio) / (1 + void_ratio) * water_density

        # 计算浮密度
        submerged_density = (specific_gravity - 1) / (1 + void_ratio) * water_density

        # 计算重度 (kN/m³)
        dry_unit_weight = dry_density * GRAVITY
        saturated_unit_weight = saturated_density * GRAVITY
        submerged_unit_weight = submerged_density * GRAVITY

        logger.debug(
            f"三相关系计算完成: e={void_ratio:.3f}, "
            f"n={porosity:.1f}%, Sr={saturation_degree:.1f}%"
        )

        return PhaseRelations(
            void_ratio=void_ratio,
            porosity=porosity,
            saturation_degree=saturation_degree,
            air_content=air_content,
            dry_density=dry_density,
            saturated_density=saturated_density,
            submerged_density=submerged_density,
            dry_unit_weight=dry_unit_weight,
            saturated_unit_weight=saturated_unit_weight,
            submerged_unit_weight=submerged_unit_weight,
        )

    def compute_atterberg_limits(
        self,
        liquid_limit: float,
        plastic_limit: float,
        natural_water_content: Optional[float] = None,
        clay_fraction: Optional[float] = None
    ) -> AtterbergLimits:
        """
        计算阿太堡界限相关指标

        参数:
            liquid_limit: 液限 (%)
            plastic_limit: 塑限 (%)
            natural_water_content: 天然含水率 (%)，可选
            clay_fraction: 粘粒含量 (%)，可选

        返回:
            AtterbergLimits: 界限含水率计算结果

        公式:
            塑性指数: Ip = wL - wP
            液性指数: IL = (w - wP) / (wL - wP)
            稠度指数: Ic = (wL - w) / (wL - wP) = 1 - IL
            活动度: A = Ip / (粘粒含量)
        """
        # 计算塑性指数
        plasticity_index = liquid_limit - plastic_limit

        if plasticity_index < 0:
            logger.warning(f"塑性指数为负值 ({plasticity_index:.1f})，请检查输入数据")

        # 计算液性指数
        liquidity_index = None
        consistency_index = None
        if natural_water_content is not None and plasticity_index > 0:
            liquidity_index = (natural_water_content - plastic_limit) / plasticity_index
            consistency_index = 1 - liquidity_index

        # 计算活动度
        activity = None
        if clay_fraction is not None and clay_fraction > 0:
            activity = plasticity_index / clay_fraction

        return AtterbergLimits(
            liquid_limit=liquid_limit,
            plastic_limit=plastic_limit,
            plasticity_index=plasticity_index,
            liquidity_index=liquidity_index,
            consistency_index=consistency_index,
            activity=activity,
        )

    def interpolate_liquid_limit(
        self,
        cone_penetrations: List[float],
        water_contents: List[float],
        target_penetration: float = 17.0
    ) -> float:
        """
        液限圆锥法插值

        根据锥入深度-含水率关系曲线，插值得到标准液限。

        参数:
            cone_penetrations: 锥入深度数组 (mm)
            water_contents: 含水率数组 (%)
            target_penetration: 目标锥入深度 (mm)，中国标准17mm

        返回:
            液限值 (%)

        方法:
            使用对数插值: lg(h) = a + b*w
            或双对数插值: lg(h) = a + b*lg(w)
        """
        h = np.array(cone_penetrations)
        w = np.array(water_contents)

        # 数据验证
        if len(h) < 2:
            raise ValueError("至少需要2个数据点进行插值")

        # 对数插值
        log_h = np.log10(h)

        # 线性回归: log(h) = a + b*w
        coeffs = np.polyfit(w, log_h, 1)
        b, a = coeffs

        # 计算目标含水率
        log_target = np.log10(target_penetration)
        liquid_limit = (log_target - a) / b

        logger.debug(f"液限插值: h={target_penetration}mm -> wL={liquid_limit:.1f}%")

        return float(liquid_limit)

    def interpolate_plastic_limit(
        self,
        roll_diameters: List[float],
        water_contents: List[float],
        target_diameter: float = 3.0
    ) -> float:
        """
        塑限搓条法计算

        参数:
            roll_diameters: 搓条直径数组 (mm)
            water_contents: 含水率数组 (%)
            target_diameter: 目标直径 (mm)，标准3mm

        返回:
            塑限值 (%)
        """
        if len(water_contents) == 1:
            return water_contents[0]

        d = np.array(roll_diameters)
        w = np.array(water_contents)

        # 线性插值
        plastic_limit = float(np.interp(target_diameter, d[::-1], w[::-1]))

        return plastic_limit

    def analyze_grain_size(
        self,
        sieve_sizes: List[float],
        passing_percentages: List[float]
    ) -> GradationParameters:
        """
        分析颗粒级配

        参数:
            sieve_sizes: 筛孔尺寸数组 (mm)
            passing_percentages: 通过百分率数组 (%)

        返回:
            GradationParameters: 级配参数
        """
        sizes = np.array(sieve_sizes)
        percentages = np.array(passing_percentages)

        # 排序（按粒径从小到大）
        sort_idx = np.argsort(sizes)
        sizes = sizes[sort_idx]
        percentages = percentages[sort_idx]

        # 创建插值函数
        interp_func = interpolate.interp1d(
            percentages, sizes,
            kind='linear',
            bounds_error=False,
            fill_value=(sizes[0], sizes[-1])
        )

        # 计算特征粒径
        d10 = float(interp_func(10.0)) if percentages.min() <= 10 else None
        d30 = float(interp_func(30.0)) if percentages.min() <= 30 else None
        d50 = float(interp_func(50.0)) if percentages.min() <= 50 else None
        d60 = float(interp_func(60.0)) if percentages.min() <= 60 else None

        # 计算不均匀系数
        cu = None
        if d10 is not None and d60 is not None and d10 > 0:
            cu = d60 / d10

        # 计算曲率系数
        cc = None
        if d10 is not None and d30 is not None and d60 is not None:
            if d10 > 0 and d60 > 0:
                cc = (d30 ** 2) / (d10 * d60)

        # 判断级配是否良好
        is_well_graded = False
        if cu is not None and cc is not None:
            is_well_graded = cu >= 5 and 1 <= cc <= 3

        # 计算平均粒径（加权平均）
        mean_grain_size = None
        if len(sizes) > 1:
            # 使用对数平均
            log_sizes = np.log10(sizes[sizes > 0])
            if len(log_sizes) > 0:
                mean_grain_size = 10 ** np.mean(log_sizes)

        logger.debug(
            f"级配分析完成: D10={d10}, D60={d60}, "
            f"Cu={cu:.2f if cu else 'N/A'}, Cc={cc:.2f if cc else 'N/A'}"
        )

        return GradationParameters(
            d10=d10,
            d30=d30,
            d50=d50,
            d60=d60,
            cu=cu,
            cc=cc,
            is_well_graded=is_well_graded,
            mean_grain_size=mean_grain_size,
        )

    def compute_relative_density(
        self,
        void_ratio: float,
        e_max: float,
        e_min: float
    ) -> float:
        """
        计算相对密度

        相对密度 Dr = (e_max - e) / (e_max - e_min) * 100

        参数:
            void_ratio: 天然孔隙比
            e_max: 最大孔隙比（最松状态）
            e_min: 最小孔隙比（最密状态）

        返回:
            相对密度 (%)
        """
        if e_max <= e_min:
            raise ValueError("最大孔隙比必须大于最小孔隙比")

        Dr = (e_max - void_ratio) / (e_max - e_min) * 100

        # 限制范围在0-100%
        Dr = max(0, min(100, Dr))

        return Dr

    def classify_relative_density(self, Dr: float) -> str:
        """
        根据相对密度划分密实度状态

        参数:
            Dr: 相对密度 (%)

        返回:
            密实度状态描述
        """
        if Dr < 15:
            return "极松"
        elif Dr < 35:
            return "松散"
        elif Dr < 65:
            return "中密"
        elif Dr < 85:
            return "密实"
        else:
            return "极密"

    def compute_compression_coefficient(
        self,
        e1: float,
        e2: float,
        p1: float,
        p2: float
    ) -> float:
        """
        计算压缩系数

        a = (e1 - e2) / (p2 - p1)

        参数:
            e1: 压力p1对应的孔隙比
            e2: 压力p2对应的孔隙比
            p1: 起始压力 (kPa)
            p2: 终止压力 (kPa)

        返回:
            压缩系数 a (1/MPa)
        """
        if p2 <= p1:
            raise ValueError("p2必须大于p1")

        # 压缩系数，单位转换 kPa -> MPa
        a = (e1 - e2) / (p2 - p1) * 1000  # 1/MPa

        return a

    def compute_compression_modulus(
        self,
        e0: float,
        a: float
    ) -> float:
        """
        计算压缩模量

        Es = (1 + e0) / a

        参数:
            e0: 初始孔隙比
            a: 压缩系数 (1/MPa)

        返回:
            压缩模量 Es (MPa)
        """
        if a <= 0:
            raise ValueError("压缩系数必须大于0")

        Es = (1 + e0) / a

        return Es

    def classify_compressibility(self, a: float) -> str:
        """
        根据压缩系数划分压缩性等级

        按照中国规范标准（100-200kPa压力段）

        参数:
            a: 压缩系数 (1/MPa)

        返回:
            压缩性等级描述
        """
        if a < 0.1:
            return "低压缩性"
        elif a < 0.5:
            return "中压缩性"
        else:
            return "高压缩性"

    def compute_specific_gravity(
        self,
        bottle_water_soil: float,
        bottle_water: float,
        dry_soil_mass: float,
        temperature: float = 20.0
    ) -> float:
        """
        计算土粒比重（比重瓶法）

        Gs = ms / (ms + m1 - m2) * Kt

        参数:
            bottle_water_soil: 瓶+水+土质量 m2 (g)
            bottle_water: 瓶+水质量 m1 (g)
            dry_soil_mass: 干土质量 ms (g)
            temperature: 试验温度 (°C)

        返回:
            土粒比重 Gs
        """
        # 温度修正系数（相对于4°C）
        Kt = 1.0  # 简化处理，实际应查表

        Gs = dry_soil_mass / (dry_soil_mass + bottle_water - bottle_water_soil) * Kt

        return Gs

    def compute_water_content(
        self,
        wet_mass: float,
        dry_mass: float
    ) -> float:
        """
        计算含水率

        w = (mw - md) / md * 100

        参数:
            wet_mass: 湿土质量 (g)
            dry_mass: 干土质量 (g)

        返回:
            含水率 (%)
        """
        if dry_mass <= 0:
            raise ValueError("干土质量必须大于0")

        w = (wet_mass - dry_mass) / dry_mass * 100

        return w

    def compute_density(
        self,
        soil_mass: float,
        volume: float,
        method: str = "cutting_ring"
    ) -> float:
        """
        计算土体密度

        ρ = m / V

        参数:
            soil_mass: 土样质量 (g)
            volume: 土样体积 (cm³)
            method: 测定方法

        返回:
            密度 (g/cm³)
        """
        if volume <= 0:
            raise ValueError("体积必须大于0")

        density = soil_mass / volume

        return density

    def batch_compute_phase_relations(
        self,
        samples: List[Dict[str, float]]
    ) -> List[PhaseRelations]:
        """
        批量计算三相关系

        参数:
            samples: 土样参数字典列表，每个字典包含:
                - water_content: 含水率 (%)
                - natural_density: 天然密度 (g/cm³)
                - specific_gravity: 土粒比重

        返回:
            PhaseRelations结果列表
        """
        results = []
        for sample in samples:
            result = self.compute_phase_relations(
                water_content=sample["water_content"],
                natural_density=sample["natural_density"],
                specific_gravity=sample["specific_gravity"]
            )
            results.append(result)

        logger.info(f"批量计算完成: {len(results)}个土样")

        return results
