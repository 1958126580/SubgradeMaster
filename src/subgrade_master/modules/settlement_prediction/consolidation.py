"""
固结分析模块
============

本模块提供一维和多维固结分析功能。

理论基础:
    1. Terzaghi一维固结理论
    2. Biot固结理论
    3. 考虑大变形的固结

分析功能:
    - 固结度计算
    - 沉降时程预测
    - 超静孔压分布
    - 固结时间估算
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np
from scipy import special
from scipy.integrate import odeint
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.gpu_accelerator import GPUAccelerator, get_gpu_accelerator
from subgrade_master.modules.settlement_prediction.models import (
    SoilLayer,
    ConsolidationResult,
    GroundProfile,
)


@dataclass
class DrainageCondition:
    """
    排水条件

    属性:
        top_drainage: 顶面是否排水
        bottom_drainage: 底面是否排水
        description: 描述
    """
    top_drainage: bool = True
    bottom_drainage: bool = True
    description: str = "双面排水"

    @property
    def drainage_factor(self) -> float:
        """排水系数（双面为1，单面为4）"""
        if self.top_drainage and self.bottom_drainage:
            return 1.0
        else:
            return 4.0


class ConsolidationAnalyzer:
    """
    固结分析器

    提供基于Terzaghi理论的固结分析功能。

    属性:
        engine: 计算引擎
        gpu: GPU加速器

    方法:
        compute_degree: 计算固结度
        compute_time_settlement: 计算沉降时程
        compute_pore_pressure: 计算超静孔压分布
        estimate_consolidation_time: 估算固结时间

    使用示例:
        >>> analyzer = ConsolidationAnalyzer()
        >>> result = analyzer.compute_time_settlement(
        ...     layers=ground.layers,
        ...     additional_stress=100,
        ...     total_time=365 * 3
        ... )
    """

    def __init__(self, engine: Optional[ComputeEngine] = None):
        """
        初始化固结分析器

        参数:
            engine: 计算引擎
        """
        self.engine = engine or get_compute_engine()
        self.gpu = get_gpu_accelerator()

        logger.debug("固结分析器已初始化")

    def compute_degree_terzaghi(
        self,
        time: float,
        H: float,
        cv: float,
        drainage: DrainageCondition = None
    ) -> float:
        """
        Terzaghi一维固结度计算

        U = 1 - Σ(2/M² * exp(-M² * Tv))
        其中 M = (2m+1)*π/2, Tv = cv*t/H²

        参数:
            time: 时间 (s)
            H: 排水路径长度 (m)
            cv: 固结系数 (m²/s)
            drainage: 排水条件

        返回:
            固结度 U (0-1)
        """
        if drainage is None:
            drainage = DrainageCondition()

        # 调整排水路径
        H_drain = H / 2 if drainage.top_drainage and drainage.bottom_drainage else H

        # 时间因子
        Tv = cv * time / (H_drain ** 2)

        # 级数求和（取前20项通常足够）
        U = 0.0
        for m in range(20):
            M = (2 * m + 1) * np.pi / 2
            term = (2 / M**2) * np.exp(-M**2 * Tv)
            U += term

        U = 1 - U

        return min(1.0, max(0.0, U))

    def compute_degree_array(
        self,
        times: np.ndarray,
        H: float,
        cv: float,
        drainage: DrainageCondition = None
    ) -> np.ndarray:
        """
        批量计算固结度

        参数:
            times: 时间数组 (s)
            H: 排水路径长度 (m)
            cv: 固结系数 (m²/s)
            drainage: 排水条件

        返回:
            固结度数组
        """
        if drainage is None:
            drainage = DrainageCondition()

        H_drain = H / 2 if drainage.top_drainage and drainage.bottom_drainage else H

        # 时间因子数组
        Tv = cv * times / (H_drain ** 2)

        # 向量化计算
        U = np.zeros_like(Tv)

        for m in range(20):
            M = (2 * m + 1) * np.pi / 2
            U += (2 / M**2) * np.exp(-M**2 * Tv)

        U = 1 - U

        return np.clip(U, 0, 1)

    def compute_time_settlement(
        self,
        layers: List[SoilLayer],
        additional_stress: float,
        total_time: float,
        n_points: int = 100,
        drainage: DrainageCondition = None
    ) -> ConsolidationResult:
        """
        计算沉降时程

        参数:
            layers: 土层列表
            additional_stress: 附加应力 (kPa)
            total_time: 总计算时间 (days)
            n_points: 时间点数
            drainage: 排水条件

        返回:
            ConsolidationResult: 固结分析结果
        """
        if not layers:
            raise ValueError("土层列表不能为空")

        if drainage is None:
            drainage = DrainageCondition()

        # 时间数组（转换为秒）
        times_days = np.linspace(0, total_time, n_points)
        times_seconds = times_days * 24 * 3600

        # 计算最终沉降
        final_settlement = 0.0
        layer_settlements = {}

        for layer in layers:
            if layer.compression_modulus is not None:
                # 使用压缩模量计算沉降
                ds = (additional_stress / (layer.compression_modulus * 1000)) * layer.thickness
            elif layer.compression_index is not None and layer.void_ratio is not None:
                # 使用e-logp关系计算沉降
                # 假设正常固结
                e0 = layer.void_ratio
                Cc = layer.compression_index
                p0 = 100  # 假设初始有效应力100kPa
                ds = (Cc * layer.thickness / (1 + e0)) * np.log10((p0 + additional_stress) / p0)
            else:
                ds = 0.0

            layer_settlements[layer.name] = ds
            final_settlement += ds

        # 计算加权平均固结系数和排水路径
        total_thickness = sum(l.thickness for l in layers)
        avg_cv = 0.0
        valid_layers = 0

        for layer in layers:
            if layer.cv is not None:
                avg_cv += layer.cv * layer.thickness
                valid_layers += 1

        if valid_layers > 0:
            avg_cv = avg_cv / total_thickness
        else:
            # 使用经验值
            avg_cv = 1e-7  # m²/s

        # 计算固结度时程
        degrees = self.compute_degree_array(times_seconds, total_thickness, avg_cv, drainage)

        # 沉降时程
        settlements = degrees * final_settlement

        # 估算t50和t90
        Tv50 = 0.197  # 50%固结对应的时间因子
        Tv90 = 0.848  # 90%固结对应的时间因子

        H_drain = total_thickness / 2 if drainage.top_drainage and drainage.bottom_drainage else total_thickness

        t50 = Tv50 * H_drain**2 / avg_cv / 86400  # 转换为天
        t90 = Tv90 * H_drain**2 / avg_cv / 86400

        logger.debug(
            f"固结分析完成: 最终沉降={final_settlement*1000:.1f}mm, "
            f"t50={t50:.1f}天, t90={t90:.1f}天"
        )

        return ConsolidationResult(
            times=times_days,
            settlements=settlements,
            degrees=degrees * 100,  # 转换为百分比
            final_settlement=final_settlement,
            t50=t50,
            t90=t90
        )

    def compute_pore_pressure_distribution(
        self,
        H: float,
        cv: float,
        initial_excess_pressure: float,
        time: float,
        n_points: int = 50,
        drainage: DrainageCondition = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算超静孔压分布

        参数:
            H: 土层厚度 (m)
            cv: 固结系数 (m²/s)
            initial_excess_pressure: 初始超静孔压 (kPa)
            time: 时间 (s)
            n_points: 深度点数
            drainage: 排水条件

        返回:
            (深度数组, 孔压数组)
        """
        if drainage is None:
            drainage = DrainageCondition()

        z = np.linspace(0, H, n_points)

        if drainage.top_drainage and drainage.bottom_drainage:
            # 双面排水
            H_drain = H / 2
            Tv = cv * time / (H_drain ** 2)

            u = np.zeros_like(z)
            for m in range(20):
                M = (2 * m + 1) * np.pi / 2
                u += (2 / M) * np.sin(M * z / H_drain) * np.exp(-M**2 * Tv)

            u = initial_excess_pressure * u

        elif drainage.top_drainage:
            # 顶面单面排水
            Tv = cv * time / (H ** 2)

            u = np.zeros_like(z)
            for m in range(20):
                M = (2 * m + 1) * np.pi / 2
                u += (4 / (np.pi * (2*m + 1))) * np.sin(M * z / H) * np.exp(-M**2 * Tv)

            u = initial_excess_pressure * u

        else:
            # 底面单面排水
            Tv = cv * time / (H ** 2)

            u = np.zeros_like(z)
            for m in range(20):
                M = (2 * m + 1) * np.pi / 2
                u += (4 / (np.pi * (2*m + 1))) * np.sin(M * (H - z) / H) * np.exp(-M**2 * Tv)

            u = initial_excess_pressure * u

        return z, u

    def estimate_consolidation_time(
        self,
        H: float,
        cv: float,
        target_degree: float = 0.9,
        drainage: DrainageCondition = None
    ) -> float:
        """
        估算固结时间

        参数:
            H: 土层厚度 (m)
            cv: 固结系数 (m²/s)
            target_degree: 目标固结度 (0-1)
            drainage: 排水条件

        返回:
            固结时间 (days)
        """
        if drainage is None:
            drainage = DrainageCondition()

        H_drain = H / 2 if drainage.top_drainage and drainage.bottom_drainage else H

        # 根据目标固结度计算时间因子
        if target_degree < 0.6:
            # 小于60%时使用近似公式
            Tv = (np.pi / 4) * target_degree ** 2
        else:
            # 大于60%时使用对数公式
            Tv = -0.933 * np.log10(1 - target_degree) - 0.085

        # 计算时间
        t_seconds = Tv * H_drain**2 / cv
        t_days = t_seconds / 86400

        return t_days

    def multilayer_consolidation(
        self,
        layers: List[SoilLayer],
        additional_stresses: List[float],
        total_time: float,
        n_points: int = 100
    ) -> ConsolidationResult:
        """
        多层土固结分析

        考虑各层不同的固结系数。

        参数:
            layers: 土层列表
            additional_stresses: 各层附加应力列表 (kPa)
            total_time: 总计算时间 (days)
            n_points: 时间点数

        返回:
            ConsolidationResult: 固结分析结果
        """
        if len(layers) != len(additional_stresses):
            raise ValueError("土层数和附加应力数必须相同")

        times_days = np.linspace(0, total_time, n_points)
        total_settlement = np.zeros(n_points)
        total_final = 0.0

        for layer, stress in zip(layers, additional_stresses):
            # 计算该层最终沉降
            if layer.compression_modulus is not None:
                final = (stress / (layer.compression_modulus * 1000)) * layer.thickness
            else:
                final = 0.01 * layer.thickness  # 默认1%应变

            total_final += final

            # 计算该层固结时程
            if layer.cv is not None:
                cv = layer.cv
            else:
                cv = 1e-7

            times_seconds = times_days * 86400
            degrees = self.compute_degree_array(times_seconds, layer.thickness, cv)
            total_settlement += degrees * final

        # 总固结度
        total_degrees = total_settlement / total_final * 100 if total_final > 0 else np.zeros(n_points)

        return ConsolidationResult(
            times=times_days,
            settlements=total_settlement,
            degrees=total_degrees,
            final_settlement=total_final
        )

    def radial_consolidation(
        self,
        drain_spacing: float,
        drain_diameter: float,
        cv_h: float,
        time: float,
        smear_ratio: float = 3.0,
        well_resistance: float = 0.0
    ) -> float:
        """
        径向固结（排水板/砂井）

        使用Barron解计算径向固结度。

        参数:
            drain_spacing: 排水体间距 (m)
            drain_diameter: 排水体直径 (m)
            cv_h: 水平向固结系数 (m²/s)
            time: 时间 (s)
            smear_ratio: 涂抹区直径/排水体直径
            well_resistance: 井阻系数

        返回:
            径向固结度 Ur (0-1)
        """
        # 等效影响半径
        # 正方形布置: re = 0.564 * S
        # 三角形布置: re = 0.525 * S
        re = 0.564 * drain_spacing

        # 排水体半径
        rw = drain_diameter / 2

        # 涂抹区半径
        rs = rw * smear_ratio

        # n = re / rw
        n = re / rw

        # 径向固结时间因子
        Th = cv_h * time / (4 * re**2)

        # F(n) 函数
        F_n = np.log(n) - 0.75 + (1/n**2) * (1 - 1/(4*n**2))

        # 涂抹效应修正
        if smear_ratio > 1:
            s = rs / rw
            kh_ks = 2.0  # 假设水平渗透系数/涂抹区渗透系数 = 2
            F_s = ((kh_ks - 1) / kh_ks) * np.log(s)
            F_n += F_s

        # 井阻效应修正
        F_w = well_resistance

        # 修正后的F
        F = F_n + F_w

        # 径向固结度
        Ur = 1 - np.exp(-8 * Th / F)

        return min(1.0, max(0.0, Ur))

    def combined_consolidation(
        self,
        vertical_degree: float,
        radial_degree: float
    ) -> float:
        """
        联合固结度

        U = 1 - (1 - Uv) * (1 - Ur)

        参数:
            vertical_degree: 竖向固结度 (0-1)
            radial_degree: 径向固结度 (0-1)

        返回:
            联合固结度 (0-1)
        """
        return 1 - (1 - vertical_degree) * (1 - radial_degree)
