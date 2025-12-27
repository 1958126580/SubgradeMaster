"""
压实分析模块
============

本模块提供压实试验数据分析和压实度评价功能，包括：

1. 击实试验分析:
    - 击实曲线拟合
    - 最大干密度确定
    - 最优含水率计算
    - 零气孔曲线绘制

2. 压实度评价:
    - 现场压实度计算
    - 压实度统计分析
    - 质量评价

3. 压实参数计算:
    - 压实系数
    - 相对压实度
    - 压实功计算

参考规范:
    - JTG 3430-2020 公路土工试验规程
    - JTG F10-2006 公路路基施工技术规范
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import optimize, interpolate
from scipy.stats import t as t_dist
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.constants import COMPACTION_REQUIREMENTS
from subgrade_master.modules.soil_analysis.models import CompactionTestResult


@dataclass
class CompactionCurveResult:
    """
    击实曲线分析结果

    属性:
        max_dry_density: 最大干密度 ρd_max (g/cm³)
        optimum_water_content: 最优含水率 wopt (%)
        curve_coefficients: 拟合曲线系数
        r_squared: 拟合决定系数
        saturation_line: 零气孔曲线数据
    """
    max_dry_density: float
    optimum_water_content: float
    curve_coefficients: List[float]
    r_squared: float
    saturation_line: Optional[Dict[str, List[float]]] = None


@dataclass
class CompactionQualityResult:
    """
    压实质量评价结果

    属性:
        compaction_degree: 压实度 K (%)
        is_qualified: 是否合格
        requirement: 规范要求值 (%)
        deviation: 与要求值偏差 (%)
        evaluation: 评价等级
    """
    compaction_degree: float
    is_qualified: bool
    requirement: float
    deviation: float
    evaluation: str


@dataclass
class CompactionStatistics:
    """
    压实度统计结果

    属性:
        count: 样本数
        mean: 平均值 (%)
        std: 标准差 (%)
        cv: 变异系数 (%)
        min_value: 最小值 (%)
        max_value: 最大值 (%)
        qualification_rate: 合格率 (%)
        representative_value: 代表值 (%)
    """
    count: int
    mean: float
    std: float
    cv: float
    min_value: float
    max_value: float
    qualification_rate: float
    representative_value: float


class CompactionAnalysis:
    """
    压实分析器

    提供压实试验数据分析和质量评价功能。

    属性:
        engine: 计算引擎

    方法:
        fit_compaction_curve: 拟合击实曲线
        compute_compaction_degree: 计算压实度
        evaluate_quality: 评价压实质量
        compute_statistics: 统计分析

    使用示例:
        >>> ca = CompactionAnalysis()
        >>> result = ca.fit_compaction_curve(
        ...     water_contents=[8, 10, 12, 14, 16],
        ...     dry_densities=[1.75, 1.82, 1.88, 1.85, 1.78]
        ... )
    """

    def __init__(self, engine: Optional[ComputeEngine] = None):
        """
        初始化压实分析器

        参数:
            engine: 计算引擎实例（可选）
        """
        self.engine = engine or get_compute_engine()
        logger.debug("压实分析器已初始化")

    def fit_compaction_curve(
        self,
        water_contents: List[float],
        dry_densities: List[float],
        specific_gravity: float = 2.70,
        degree: int = 2
    ) -> CompactionCurveResult:
        """
        拟合击实曲线

        使用多项式拟合击实曲线，确定最大干密度和最优含水率。

        参数:
            water_contents: 含水率数组 (%)
            dry_densities: 干密度数组 (g/cm³)
            specific_gravity: 土粒比重，用于绘制零气孔曲线
            degree: 拟合多项式阶数

        返回:
            CompactionCurveResult: 击实曲线分析结果
        """
        w = np.array(water_contents)
        rho_d = np.array(dry_densities)

        if len(w) < 3:
            raise ValueError("至少需要3个数据点进行拟合")

        # 多项式拟合
        coeffs = np.polyfit(w, rho_d, degree)
        poly = np.poly1d(coeffs)

        # 计算R²
        rho_pred = poly(w)
        ss_res = np.sum((rho_d - rho_pred) ** 2)
        ss_tot = np.sum((rho_d - np.mean(rho_d)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # 找到最大干密度和最优含水率
        # 对多项式求导，找到极值点
        poly_deriv = np.polyder(poly)
        critical_points = np.roots(poly_deriv)

        # 筛选有效的极值点
        valid_points = []
        for cp in critical_points:
            if np.isreal(cp):
                cp_real = np.real(cp)
                if w.min() <= cp_real <= w.max():
                    valid_points.append(cp_real)

        if valid_points:
            # 找到最大值点
            densities_at_points = [poly(cp) for cp in valid_points]
            max_idx = np.argmax(densities_at_points)
            optimum_water_content = float(valid_points[max_idx])
            max_dry_density = float(poly(optimum_water_content))
        else:
            # 如果没有有效极值点，使用数据中的最大值
            max_idx = np.argmax(rho_d)
            optimum_water_content = float(w[max_idx])
            max_dry_density = float(rho_d[max_idx])

        # 计算零气孔曲线（饱和线）
        # ρd = ρw * Gs / (1 + w * Gs)
        w_sat = np.linspace(w.min(), w.max(), 50)
        rho_d_sat = 1.0 * specific_gravity / (1 + w_sat / 100 * specific_gravity)

        saturation_line = {
            "water_content": w_sat.tolist(),
            "dry_density": rho_d_sat.tolist(),
        }

        logger.debug(
            f"击实曲线拟合: ρd_max={max_dry_density:.3f}g/cm³, "
            f"wopt={optimum_water_content:.1f}%, R²={r_squared:.4f}"
        )

        return CompactionCurveResult(
            max_dry_density=max_dry_density,
            optimum_water_content=optimum_water_content,
            curve_coefficients=coeffs.tolist(),
            r_squared=r_squared,
            saturation_line=saturation_line,
        )

    def compute_compaction_degree(
        self,
        field_dry_density: float,
        max_dry_density: float
    ) -> float:
        """
        计算压实度

        K = ρd / ρd_max × 100%

        参数:
            field_dry_density: 现场干密度 (g/cm³)
            max_dry_density: 最大干密度 (g/cm³)

        返回:
            压实度 (%)
        """
        if max_dry_density <= 0:
            raise ValueError("最大干密度必须大于0")

        K = (field_dry_density / max_dry_density) * 100

        return K

    def evaluate_quality(
        self,
        compaction_degree: float,
        road_class: str = "highway",
        layer_position: str = "surface_0_30cm"
    ) -> CompactionQualityResult:
        """
        评价压实质量

        参数:
            compaction_degree: 压实度 (%)
            road_class: 公路等级 (highway/class_1/class_2/class_3_and_below)
            layer_position: 层位 (surface_0_30cm/surface_30_80cm/below_80cm/subgrade_fill)

        返回:
            CompactionQualityResult: 质量评价结果
        """
        # 获取规范要求
        if road_class not in COMPACTION_REQUIREMENTS:
            road_class = "highway"  # 默认使用高速公路标准

        requirements = COMPACTION_REQUIREMENTS[road_class]
        if layer_position not in requirements:
            layer_position = "surface_0_30cm"

        requirement = requirements[layer_position]

        # 计算偏差
        deviation = compaction_degree - requirement

        # 判断是否合格
        is_qualified = compaction_degree >= requirement

        # 评价等级
        if deviation >= 2:
            evaluation = "优秀"
        elif deviation >= 0:
            evaluation = "合格"
        elif deviation >= -1:
            evaluation = "基本合格"
        else:
            evaluation = "不合格"

        return CompactionQualityResult(
            compaction_degree=compaction_degree,
            is_qualified=is_qualified,
            requirement=requirement,
            deviation=deviation,
            evaluation=evaluation,
        )

    def compute_statistics(
        self,
        compaction_degrees: List[float],
        requirement: float = 93.0,
        confidence_level: float = 0.95
    ) -> CompactionStatistics:
        """
        压实度统计分析

        参数:
            compaction_degrees: 压实度数据数组 (%)
            requirement: 规范要求值 (%)
            confidence_level: 置信水平

        返回:
            CompactionStatistics: 统计结果
        """
        K = np.array(compaction_degrees)
        n = len(K)

        if n < 2:
            raise ValueError("至少需要2个数据点进行统计")

        # 基本统计量
        mean = float(np.mean(K))
        std = float(np.std(K, ddof=1))
        cv = std / mean * 100 if mean > 0 else 0
        min_value = float(np.min(K))
        max_value = float(np.max(K))

        # 合格率
        qualified_count = np.sum(K >= requirement)
        qualification_rate = qualified_count / n * 100

        # 代表值（考虑抽样误差）
        # 代表值 = 平均值 - t * s / sqrt(n)
        alpha = 1 - confidence_level
        t_value = t_dist.ppf(1 - alpha, n - 1)
        representative_value = mean - t_value * std / np.sqrt(n)

        logger.debug(
            f"压实度统计: n={n}, 均值={mean:.1f}%, "
            f"标准差={std:.2f}%, 合格率={qualification_rate:.1f}%"
        )

        return CompactionStatistics(
            count=n,
            mean=mean,
            std=std,
            cv=cv,
            min_value=min_value,
            max_value=max_value,
            qualification_rate=qualification_rate,
            representative_value=representative_value,
        )

    def compute_compaction_energy(
        self,
        hammer_weight: float,
        drop_height: float,
        layer_count: int,
        blows_per_layer: int,
        mold_volume: float
    ) -> float:
        """
        计算击实功

        E = (W * H * N * n) / V

        参数:
            hammer_weight: 击锤重量 (kg)
            drop_height: 落高 (m)
            layer_count: 击实层数
            blows_per_layer: 每层击数
            mold_volume: 试筒容积 (cm³)

        返回:
            击实功 (kJ/m³)
        """
        # 转换单位
        W = hammer_weight * 9.81 / 1000  # kN
        H = drop_height  # m
        V = mold_volume / 1e6  # m³

        # 计算击实功
        E = (W * H * layer_count * blows_per_layer) / V  # kJ/m³

        return E

    def standard_compaction_energy(self, test_type: str = "standard") -> float:
        """
        获取标准击实功

        参数:
            test_type: 试验类型 (standard/modified/light/heavy)

        返回:
            标准击实功 (kJ/m³)
        """
        energies = {
            "light": 592.2,      # 轻型击实
            "standard": 592.2,   # 标准击实
            "heavy": 2684.9,     # 重型击实
            "modified": 2684.9,  # 改良击实
        }

        return energies.get(test_type.lower(), 592.2)

    def correct_for_oversize(
        self,
        max_dry_density: float,
        oversize_content: float,
        oversize_specific_gravity: float = 2.65
    ) -> float:
        """
        超粒径校正

        对于含有超粒径颗粒的土，需要对击实试验结果进行校正。

        参数:
            max_dry_density: 原始最大干密度 (g/cm³)
            oversize_content: 超粒径颗粒含量 (%)
            oversize_specific_gravity: 超粒径颗粒比重

        返回:
            校正后的最大干密度 (g/cm³)
        """
        P = oversize_content / 100  # 转换为小数
        Gs = oversize_specific_gravity
        rho_d = max_dry_density

        # 校正公式
        rho_d_corrected = rho_d / (1 - P * (1 - rho_d / Gs))

        return rho_d_corrected

    def determine_fill_thickness(
        self,
        compaction_degree: float,
        required_degree: float,
        current_thickness: float
    ) -> float:
        """
        根据压实度确定松铺厚度

        参数:
            compaction_degree: 当前压实度 (%)
            required_degree: 要求压实度 (%)
            current_thickness: 当前松铺厚度 (m)

        返回:
            建议的松铺厚度 (m)
        """
        if compaction_degree >= required_degree:
            # 已满足要求，可适当增加厚度
            factor = 1.05
        else:
            # 未满足要求，需要减少厚度
            factor = compaction_degree / required_degree * 0.95

        suggested_thickness = current_thickness * factor

        # 限制在合理范围内
        suggested_thickness = max(0.15, min(0.50, suggested_thickness))

        return suggested_thickness

    def batch_evaluate(
        self,
        field_data: List[Dict[str, float]],
        max_dry_density: float,
        road_class: str = "highway",
        layer_position: str = "surface_0_30cm"
    ) -> Tuple[List[CompactionQualityResult], CompactionStatistics]:
        """
        批量评价压实质量

        参数:
            field_data: 现场数据列表，每项包含 {"dry_density": float, ...}
            max_dry_density: 最大干密度 (g/cm³)
            road_class: 公路等级
            layer_position: 层位

        返回:
            (单点评价结果列表, 统计结果)
        """
        results = []
        compaction_degrees = []

        for data in field_data:
            dry_density = data.get("dry_density", 0)
            K = self.compute_compaction_degree(dry_density, max_dry_density)
            compaction_degrees.append(K)

            quality = self.evaluate_quality(K, road_class, layer_position)
            results.append(quality)

        # 获取规范要求
        requirements = COMPACTION_REQUIREMENTS.get(road_class, COMPACTION_REQUIREMENTS["highway"])
        requirement = requirements.get(layer_position, 93.0)

        # 统计分析
        stats = self.compute_statistics(compaction_degrees, requirement)

        logger.info(
            f"批量评价完成: {len(results)}个点, "
            f"合格率={stats.qualification_rate:.1f}%"
        )

        return results, stats
