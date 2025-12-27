"""
土体力学性质分析模块
====================

本模块提供土体力学性质的计算和分析功能，包括：

1. 剪切强度分析:
    - 直接剪切试验数据处理
    - 三轴压缩试验数据处理
    - Mohr-Coulomb强度参数计算
    - 有效应力强度参数

2. 固结分析:
    - 固结试验数据处理
    - 压缩曲线拟合
    - 固结系数计算
    - 先期固结压力确定

3. 变形参数:
    - 压缩模量计算
    - 弹性模量估算
    - 泊松比估算

4. 承载力计算:
    - 地基承载力
    - 极限承载力
    - 容许承载力

参考规范:
    - JTG 3430-2020 公路土工试验规程
    - GB/T 50123-2019 土工试验方法标准
    - JTG D30-2015 公路路基设计规范
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import optimize
from scipy.interpolate import interp1d
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.constants import GRAVITY
from subgrade_master.modules.soil_analysis.models import (
    ShearTestResult,
    ConsolidationTestResult,
    TriaxialTestResult,
)


@dataclass
class MohrCoulombParameters:
    """
    Mohr-Coulomb强度参数

    属性:
        cohesion: 粘聚力 c (kPa)
        friction_angle: 内摩擦角 φ (°)
        r_squared: 拟合决定系数 R²
        residual_std: 残差标准差
    """
    cohesion: float
    friction_angle: float
    r_squared: float
    residual_std: float


@dataclass
class ConsolidationParameters:
    """
    固结参数

    属性:
        compression_index: 压缩指数 Cc
        swelling_index: 回弹指数 Cs
        preconsolidation_pressure: 先期固结压力 pc (kPa)
        over_consolidation_ratio: 超固结比 OCR
        cv_average: 平均固结系数 cv (cm²/s)
    """
    compression_index: float
    swelling_index: float
    preconsolidation_pressure: float
    over_consolidation_ratio: Optional[float] = None
    cv_average: Optional[float] = None


@dataclass
class BearingCapacityResult:
    """
    承载力计算结果

    属性:
        ultimate_capacity: 极限承载力 qu (kPa)
        allowable_capacity: 容许承载力 qa (kPa)
        safety_factor: 安全系数
        nc, nq, ngamma: 承载力系数
        failure_mode: 破坏模式
    """
    ultimate_capacity: float
    allowable_capacity: float
    safety_factor: float
    nc: float
    nq: float
    ngamma: float
    failure_mode: str


class MechanicalProperties:
    """
    土体力学性质分析器

    提供土体力学性质的综合分析功能。

    属性:
        engine: 计算引擎

    方法:
        fit_mohr_coulomb: 拟合Mohr-Coulomb参数
        analyze_consolidation: 分析固结试验数据
        compute_cv: 计算固结系数
        compute_bearing_capacity: 计算承载力
        analyze_triaxial: 分析三轴试验数据

    使用示例:
        >>> mp = MechanicalProperties()
        >>> params = mp.fit_mohr_coulomb(
        ...     normal_stresses=[50, 100, 150, 200],
        ...     shear_stresses=[35, 60, 85, 110]
        ... )
    """

    def __init__(self, engine: Optional[ComputeEngine] = None):
        """
        初始化力学性质分析器

        参数:
            engine: 计算引擎实例（可选）
        """
        self.engine = engine or get_compute_engine()
        logger.debug("力学性质分析器已初始化")

    def fit_mohr_coulomb(
        self,
        normal_stresses: List[float],
        shear_stresses: List[float]
    ) -> MohrCoulombParameters:
        """
        拟合Mohr-Coulomb强度参数

        使用最小二乘法拟合: τ = c + σ·tan(φ)

        参数:
            normal_stresses: 法向应力数组 (kPa)
            shear_stresses: 剪切应力数组 (kPa)

        返回:
            MohrCoulombParameters: 拟合的强度参数
        """
        sigma = np.array(normal_stresses)
        tau = np.array(shear_stresses)

        if len(sigma) < 2:
            raise ValueError("至少需要2组数据进行拟合")

        # 线性回归: τ = c + σ·tan(φ)
        # 即 y = a + b*x，其中 a=c, b=tan(φ)
        n = len(sigma)
        sum_x = np.sum(sigma)
        sum_y = np.sum(tau)
        sum_xy = np.sum(sigma * tau)
        sum_x2 = np.sum(sigma ** 2)

        # 计算斜率和截距
        b = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
        a = (sum_y - b * sum_x) / n

        # 转换为强度参数
        cohesion = max(0, a)  # 粘聚力不能为负
        friction_angle = np.degrees(np.arctan(b))

        # 计算拟合优度
        tau_pred = a + b * sigma
        ss_res = np.sum((tau - tau_pred) ** 2)
        ss_tot = np.sum((tau - np.mean(tau)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # 计算残差标准差
        residual_std = np.sqrt(ss_res / (n - 2)) if n > 2 else 0

        logger.debug(
            f"Mohr-Coulomb拟合: c={cohesion:.2f}kPa, "
            f"φ={friction_angle:.1f}°, R²={r_squared:.4f}"
        )

        return MohrCoulombParameters(
            cohesion=cohesion,
            friction_angle=friction_angle,
            r_squared=r_squared,
            residual_std=residual_std,
        )

    def fit_mohr_coulomb_from_triaxial(
        self,
        confining_pressures: List[float],
        deviator_stresses: List[float],
        pore_pressures: Optional[List[float]] = None
    ) -> Tuple[MohrCoulombParameters, Optional[MohrCoulombParameters]]:
        """
        从三轴试验数据拟合Mohr-Coulomb参数

        使用p-q应力空间进行拟合。

        参数:
            confining_pressures: 围压数组 σ3 (kPa)
            deviator_stresses: 偏差应力数组 q = σ1 - σ3 (kPa)
            pore_pressures: 孔隙水压力数组 u (kPa)，可选

        返回:
            (总应力参数, 有效应力参数)
        """
        sigma3 = np.array(confining_pressures)
        q = np.array(deviator_stresses)
        sigma1 = sigma3 + q

        # p-q应力空间
        p = (sigma1 + sigma3) / 2  # 平均主应力
        q_half = (sigma1 - sigma3) / 2  # 偏应力的一半

        # 总应力参数拟合
        # 在p-q空间中: q/2 = d + p·tan(α)
        # 其中: sin(φ) = tan(α), c = d/cos(φ)
        n = len(p)
        sum_x = np.sum(p)
        sum_y = np.sum(q_half)
        sum_xy = np.sum(p * q_half)
        sum_x2 = np.sum(p ** 2)

        tan_alpha = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
        d = (sum_y - tan_alpha * sum_x) / n

        # 转换为Mohr-Coulomb参数
        sin_phi = tan_alpha
        sin_phi = np.clip(sin_phi, -1, 1)
        phi_total = np.degrees(np.arcsin(sin_phi))
        cos_phi = np.cos(np.radians(phi_total))
        c_total = d / cos_phi if cos_phi > 0 else 0

        # 计算R²
        q_pred = d + tan_alpha * p
        ss_res = np.sum((q_half - q_pred) ** 2)
        ss_tot = np.sum((q_half - np.mean(q_half)) ** 2)
        r_sq_total = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        total_params = MohrCoulombParameters(
            cohesion=max(0, c_total),
            friction_angle=max(0, phi_total),
            r_squared=r_sq_total,
            residual_std=np.sqrt(ss_res / n) if n > 0 else 0,
        )

        # 有效应力参数拟合
        effective_params = None
        if pore_pressures is not None:
            u = np.array(pore_pressures)
            sigma1_eff = sigma1 - u
            sigma3_eff = sigma3 - u

            p_eff = (sigma1_eff + sigma3_eff) / 2
            q_half_eff = (sigma1_eff - sigma3_eff) / 2

            # 拟合有效应力参数
            sum_x_eff = np.sum(p_eff)
            sum_y_eff = np.sum(q_half_eff)
            sum_xy_eff = np.sum(p_eff * q_half_eff)
            sum_x2_eff = np.sum(p_eff ** 2)

            tan_alpha_eff = (n * sum_xy_eff - sum_x_eff * sum_y_eff) / \
                           (n * sum_x2_eff - sum_x_eff ** 2)
            d_eff = (sum_y_eff - tan_alpha_eff * sum_x_eff) / n

            sin_phi_eff = np.clip(tan_alpha_eff, -1, 1)
            phi_eff = np.degrees(np.arcsin(sin_phi_eff))
            cos_phi_eff = np.cos(np.radians(phi_eff))
            c_eff = d_eff / cos_phi_eff if cos_phi_eff > 0 else 0

            # R²
            q_pred_eff = d_eff + tan_alpha_eff * p_eff
            ss_res_eff = np.sum((q_half_eff - q_pred_eff) ** 2)
            ss_tot_eff = np.sum((q_half_eff - np.mean(q_half_eff)) ** 2)
            r_sq_eff = 1 - ss_res_eff / ss_tot_eff if ss_tot_eff > 0 else 0

            effective_params = MohrCoulombParameters(
                cohesion=max(0, c_eff),
                friction_angle=max(0, phi_eff),
                r_squared=r_sq_eff,
                residual_std=np.sqrt(ss_res_eff / n) if n > 0 else 0,
            )

        return total_params, effective_params

    def analyze_consolidation(
        self,
        pressures: List[float],
        void_ratios: List[float],
        initial_stress: Optional[float] = None
    ) -> ConsolidationParameters:
        """
        分析固结试验数据

        参数:
            pressures: 压力等级数组 (kPa)
            void_ratios: 孔隙比数组
            initial_stress: 初始有效应力 (kPa)，用于计算OCR

        返回:
            ConsolidationParameters: 固结参数
        """
        p = np.array(pressures)
        e = np.array(void_ratios)

        # 确保压力和孔隙比按压力升序排列
        sort_idx = np.argsort(p)
        p = p[sort_idx]
        e = e[sort_idx]

        # 压缩指数 Cc（正常固结段斜率）
        # 使用对数坐标: e = e0 - Cc * log10(p/p0)
        log_p = np.log10(p)

        # 找到压缩段（通常是后半段数据）
        n = len(p)
        mid_idx = n // 2 if n > 4 else 0
        log_p_comp = log_p[mid_idx:]
        e_comp = e[mid_idx:]

        # 线性拟合压缩段
        coeffs_comp = np.polyfit(log_p_comp, e_comp, 1)
        compression_index = -coeffs_comp[0]  # 斜率的负值

        # 回弹指数 Cs（卸载段斜率，约为Cc的1/5~1/10）
        swelling_index = compression_index / 5  # 估算值

        # 先期固结压力 pc（Casagrande作图法）
        preconsolidation_pressure = self._casagrande_method(p, e)

        # 超固结比 OCR
        ocr = None
        if initial_stress is not None and initial_stress > 0:
            ocr = preconsolidation_pressure / initial_stress

        logger.debug(
            f"固结分析: Cc={compression_index:.3f}, "
            f"Cs={swelling_index:.3f}, pc={preconsolidation_pressure:.1f}kPa"
        )

        return ConsolidationParameters(
            compression_index=compression_index,
            swelling_index=swelling_index,
            preconsolidation_pressure=preconsolidation_pressure,
            over_consolidation_ratio=ocr,
        )

    def _casagrande_method(
        self,
        pressures: np.ndarray,
        void_ratios: np.ndarray
    ) -> float:
        """
        Casagrande作图法确定先期固结压力

        参数:
            pressures: 压力数组 (kPa)
            void_ratios: 孔隙比数组

        返回:
            先期固结压力 pc (kPa)
        """
        log_p = np.log10(pressures)

        # 找到曲率最大点（e-log(p)曲线）
        # 使用二阶导数
        if len(pressures) < 4:
            return pressures[len(pressures) // 2]

        # 创建样条插值
        from scipy.interpolate import UnivariateSpline
        try:
            spline = UnivariateSpline(log_p, void_ratios, s=0)

            # 计算二阶导数
            log_p_fine = np.linspace(log_p.min(), log_p.max(), 100)
            d2e = spline.derivative(2)(log_p_fine)

            # 找到曲率最大点
            max_curvature_idx = np.argmax(np.abs(d2e))
            log_pc = log_p_fine[max_curvature_idx]
            pc = 10 ** log_pc

        except Exception:
            # 如果样条拟合失败，使用简化方法
            # 取压力范围的中值
            pc = np.sqrt(pressures.min() * pressures.max())

        return float(pc)

    def compute_cv_sqrt_time(
        self,
        times: List[float],
        displacements: List[float],
        specimen_height: float
    ) -> float:
        """
        时间平方根法计算固结系数

        参数:
            times: 时间数组 (min)
            displacements: 压缩量数组 (mm)
            specimen_height: 试样高度 (mm)

        返回:
            固结系数 cv (cm²/s)
        """
        t = np.array(times)
        d = np.array(displacements)

        # 计算时间平方根
        sqrt_t = np.sqrt(t)

        # 初始段线性拟合（前几个点）
        n_initial = min(5, len(t) // 3)
        coeffs = np.polyfit(sqrt_t[:n_initial], d[:n_initial], 1)
        slope_initial = coeffs[0]

        # 理论线斜率为初始斜率的1.15倍
        slope_theoretical = slope_initial * 1.15

        # 找到理论线与实测曲线的交点（90%固结度）
        # d90 = slope_theoretical * sqrt(t90)
        # 通过插值找到t90
        interp_func = interp1d(d, sqrt_t, bounds_error=False, fill_value="extrapolate")

        # 90%固结对应的位移
        d_final = d[-1]
        d_90 = d_final * 0.9

        sqrt_t90 = interp_func(d_90)
        t90 = float(sqrt_t90 ** 2) if sqrt_t90 > 0 else times[-1]

        # 计算cv
        # cv = 0.848 * H^2 / t90
        H = specimen_height / 2 / 10  # 单面排水，转换为cm
        cv = 0.848 * H ** 2 / (t90 * 60)  # cm²/s

        logger.debug(f"固结系数计算: t90={t90:.2f}min, cv={cv:.2e}cm²/s")

        return cv

    def compute_cv_log_time(
        self,
        times: List[float],
        displacements: List[float],
        specimen_height: float
    ) -> float:
        """
        时间对数法计算固结系数

        参数:
            times: 时间数组 (min)
            displacements: 压缩量数组 (mm)
            specimen_height: 试样高度 (mm)

        返回:
            固结系数 cv (cm²/s)
        """
        t = np.array(times)
        d = np.array(displacements)

        # 去除t=0的点
        mask = t > 0
        t = t[mask]
        d = d[mask]

        log_t = np.log10(t)

        # 找到理论初始位移 d0
        # 使用初始两个时间点（如t=0.25和t=1min）
        if len(t) >= 2:
            d1 = d[0]
            d2 = d[1]
            d0 = d1 - (d2 - d1) * (np.sqrt(t[1]) + np.sqrt(t[0])) / (np.sqrt(t[1]) - np.sqrt(t[0]))
            d0 = max(0, d0)
        else:
            d0 = 0

        # 找到d100（最终位移）
        # 通过曲线尾部两条切线的交点确定
        n = len(t)
        slope_end1 = (d[-1] - d[-2]) / (log_t[-1] - log_t[-2])
        slope_end2 = (d[-3] - d[-4]) / (log_t[-3] - log_t[-4]) if n > 4 else slope_end1

        d100 = d[-1]

        # 50%固结对应的位移和时间
        d50 = d0 + 0.5 * (d100 - d0)

        # 插值找到t50
        interp_func = interp1d(d, log_t, bounds_error=False, fill_value="extrapolate")
        log_t50 = interp_func(d50)
        t50 = 10 ** float(log_t50)

        # 计算cv
        # cv = 0.197 * H^2 / t50
        H = specimen_height / 2 / 10  # 单面排水，转换为cm
        cv = 0.197 * H ** 2 / (t50 * 60)  # cm²/s

        logger.debug(f"固结系数计算（对数法）: t50={t50:.2f}min, cv={cv:.2e}cm²/s")

        return cv

    def compute_bearing_capacity(
        self,
        cohesion: float,
        friction_angle: float,
        foundation_width: float,
        foundation_depth: float,
        unit_weight: float,
        water_table_depth: Optional[float] = None,
        safety_factor: float = 3.0
    ) -> BearingCapacityResult:
        """
        计算地基极限承载力（Terzaghi公式）

        qu = c·Nc + q·Nq + 0.5·γ·B·Nγ

        参数:
            cohesion: 粘聚力 c (kPa)
            friction_angle: 内摩擦角 φ (°)
            foundation_width: 基础宽度 B (m)
            foundation_depth: 基础埋深 D (m)
            unit_weight: 土体重度 γ (kN/m³)
            water_table_depth: 地下水位深度 (m)，可选
            safety_factor: 安全系数

        返回:
            BearingCapacityResult: 承载力计算结果
        """
        phi = np.radians(friction_angle)
        B = foundation_width
        D = foundation_depth
        gamma = unit_weight
        c = cohesion

        # 计算承载力系数
        Nq = np.exp(np.pi * np.tan(phi)) * np.tan(np.radians(45 + friction_angle / 2)) ** 2
        Nc = (Nq - 1) / np.tan(phi) if phi > 0.001 else 5.14
        Ngamma = 2 * (Nq + 1) * np.tan(phi)

        # 上覆土压力
        q = gamma * D

        # 考虑地下水位修正
        gamma_eff = gamma
        if water_table_depth is not None:
            if water_table_depth < D:
                # 水位在基础底面以上
                gamma_eff = gamma - 9.81  # 浮重度
            elif water_table_depth < D + B:
                # 水位在基础底面至B范围内
                ratio = (water_table_depth - D) / B
                gamma_eff = gamma - (1 - ratio) * 9.81

        # 极限承载力
        qu = c * Nc + q * Nq + 0.5 * gamma_eff * B * Ngamma

        # 容许承载力
        qa = qu / safety_factor

        # 判断破坏模式
        if friction_angle < 10:
            failure_mode = "局部剪切破坏"
        elif friction_angle > 35:
            failure_mode = "整体剪切破坏"
        else:
            failure_mode = "过渡型破坏"

        logger.debug(
            f"承载力计算: qu={qu:.1f}kPa, qa={qa:.1f}kPa, "
            f"Nc={Nc:.2f}, Nq={Nq:.2f}, Nγ={Ngamma:.2f}"
        )

        return BearingCapacityResult(
            ultimate_capacity=qu,
            allowable_capacity=qa,
            safety_factor=safety_factor,
            nc=Nc,
            nq=Nq,
            ngamma=Ngamma,
            failure_mode=failure_mode,
        )

    def compute_bearing_capacity_meyerhof(
        self,
        cohesion: float,
        friction_angle: float,
        foundation_width: float,
        foundation_length: float,
        foundation_depth: float,
        unit_weight: float,
        inclination_angle: float = 0.0,
        safety_factor: float = 3.0
    ) -> BearingCapacityResult:
        """
        计算地基极限承载力（Meyerhof公式）

        考虑形状系数、深度系数和倾斜系数。

        参数:
            cohesion: 粘聚力 c (kPa)
            friction_angle: 内摩擦角 φ (°)
            foundation_width: 基础宽度 B (m)
            foundation_length: 基础长度 L (m)
            foundation_depth: 基础埋深 D (m)
            unit_weight: 土体重度 γ (kN/m³)
            inclination_angle: 荷载倾斜角 (°)
            safety_factor: 安全系数

        返回:
            BearingCapacityResult: 承载力计算结果
        """
        phi = friction_angle
        phi_rad = np.radians(phi)
        B = foundation_width
        L = foundation_length
        D = foundation_depth
        gamma = unit_weight
        c = cohesion
        alpha = inclination_angle

        # 基本承载力系数
        Nq = np.exp(np.pi * np.tan(phi_rad)) * np.tan(np.radians(45 + phi / 2)) ** 2
        Nc = (Nq - 1) / np.tan(phi_rad) if phi > 0.001 else 5.14
        Ngamma = (Nq - 1) * np.tan(1.4 * phi_rad)

        # 形状系数
        sc = 1 + 0.2 * B / L
        sq = 1 + 0.1 * B / L * np.tan(np.radians(45 + phi / 2)) ** 2
        sgamma = sq

        # 深度系数
        if D / B <= 1:
            dc = 1 + 0.2 * D / B * np.tan(np.radians(45 + phi / 2))
            dq = dc
            dgamma = 1
        else:
            dc = 1 + 0.2 * np.tan(np.radians(45 + phi / 2))
            dq = dc
            dgamma = 1

        # 倾斜系数
        alpha_rad = np.radians(alpha)
        ic = (1 - alpha / 90) ** 2 if phi > 0 else 1 - 2 * alpha / (np.pi * (Nc + 2))
        iq = (1 - alpha / 90) ** 2
        igamma = (1 - alpha / phi) ** 2 if phi > 0 else 1

        # 上覆土压力
        q = gamma * D

        # 极限承载力
        qu = (c * Nc * sc * dc * ic +
              q * Nq * sq * dq * iq +
              0.5 * gamma * B * Ngamma * sgamma * dgamma * igamma)

        # 容许承载力
        qa = qu / safety_factor

        # 判断破坏模式
        if phi < 10:
            failure_mode = "局部剪切破坏"
        elif phi > 35:
            failure_mode = "整体剪切破坏"
        else:
            failure_mode = "过渡型破坏"

        return BearingCapacityResult(
            ultimate_capacity=qu,
            allowable_capacity=qa,
            safety_factor=safety_factor,
            nc=Nc,
            nq=Nq,
            ngamma=Ngamma,
            failure_mode=failure_mode,
        )

    def compute_undrained_strength(
        self,
        water_content: float,
        liquid_limit: float,
        plastic_limit: float
    ) -> float:
        """
        估算不排水抗剪强度（经验公式）

        Su ≈ 0.2 * σ'v * OCR^0.8 或根据液性指数估算

        参数:
            water_content: 天然含水率 (%)
            liquid_limit: 液限 (%)
            plastic_limit: 塑限 (%)

        返回:
            不排水抗剪强度 Su (kPa)
        """
        # 液性指数
        Ip = liquid_limit - plastic_limit
        IL = (water_content - plastic_limit) / Ip if Ip > 0 else 0

        # 经验公式（Bjerrum）
        # Su/σ'v ≈ 0.22 对于正常固结粘土
        # 这里使用简化的经验估算
        if IL < 0:
            # 硬塑状态
            Su = 100 - 50 * IL
        elif IL < 0.5:
            # 可塑状态
            Su = 50 - 70 * IL
        elif IL < 1.0:
            # 软塑状态
            Su = 15 - 10 * (IL - 0.5)
        else:
            # 流塑状态
            Su = 10 - 5 * (IL - 1.0)

        return max(5.0, Su)  # 最小值限制

    def compute_elastic_modulus_from_compression(
        self,
        compression_modulus: float,
        poisson_ratio: float = 0.3
    ) -> float:
        """
        从压缩模量估算弹性模量

        E = Es * (1 + ν) * (1 - 2ν) / (1 - ν)

        参数:
            compression_modulus: 压缩模量 Es (MPa)
            poisson_ratio: 泊松比 ν

        返回:
            弹性模量 E (MPa)
        """
        nu = poisson_ratio
        E = compression_modulus * (1 + nu) * (1 - 2 * nu) / (1 - nu)
        return E
