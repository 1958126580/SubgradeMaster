"""
沉降预测主模块
==============

本模块提供沉降预测的统一接口，整合多种计算方法。

计算方法:
    1. 分层总和法
    2. 应力面积法
    3. 规范法
    4. 双曲线预测法
    5. 指数曲线法
    6. Asaoka法
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import optimize
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.parallel import ParallelExecutor, get_parallel_executor
from subgrade_master.modules.settlement_prediction.models import (
    SoilLayer,
    GroundProfile,
    SettlementResult,
    ConsolidationResult,
    TimeSettlementData,
    PredictionParameters,
)
from subgrade_master.modules.settlement_prediction.consolidation import (
    ConsolidationAnalyzer,
    DrainageCondition,
)
from subgrade_master.modules.load_calculation import LoadCalculator, DistributedLoad


@dataclass
class ImmediateSettlementResult:
    """
    瞬时沉降计算结果

    属性:
        total: 总瞬时沉降 (m)
        layer_settlements: 各层沉降
        method: 计算方法
    """
    total: float
    layer_settlements: Dict[str, float]
    method: str = "elastic"


class SettlementPredictor:
    """
    沉降预测器

    提供沉降计算和预测的统一接口。

    属性:
        engine: 计算引擎
        consolidation: 固结分析器
        load_calc: 荷载计算器

    方法:
        compute_immediate_settlement: 计算瞬时沉降
        compute_consolidation_settlement: 计算主固结沉降
        compute_secondary_settlement: 计算次固结沉降
        compute_total_settlement: 计算总沉降
        predict_settlement: 沉降预测

    使用示例:
        >>> predictor = SettlementPredictor()
        >>> result = predictor.compute_total_settlement(
        ...     ground=ground_profile,
        ...     load=distributed_load,
        ...     time=365*3
        ... )
    """

    def __init__(
        self,
        engine: Optional[ComputeEngine] = None,
        parallel: Optional[ParallelExecutor] = None
    ):
        """
        初始化沉降预测器

        参数:
            engine: 计算引擎
            parallel: 并行执行器
        """
        self.engine = engine or get_compute_engine()
        self.parallel = parallel or get_parallel_executor()
        self.consolidation = ConsolidationAnalyzer(self.engine)
        self.load_calc = LoadCalculator(self.engine, self.parallel)

        logger.info("沉降预测器已初始化")

    def compute_immediate_settlement(
        self,
        ground: GroundProfile,
        load: DistributedLoad,
        poisson_ratio: float = 0.3
    ) -> ImmediateSettlementResult:
        """
        计算瞬时沉降（弹性沉降）

        使用弹性理论计算加载后立即发生的沉降。

        参数:
            ground: 地基剖面
            load: 分布荷载
            poisson_ratio: 泊松比

        返回:
            ImmediateSettlementResult: 瞬时沉降结果
        """
        total_settlement = 0.0
        layer_settlements = {}

        # 荷载参数
        q = load.intensity
        B = min(load.width, load.length)
        L = max(load.width, load.length)

        for layer in ground.layers:
            if layer.compression_modulus is None:
                continue

            # 层中点深度
            z = layer.mid_depth

            # 计算附加应力
            stress_result = self.load_calc.compute_stress_at_point(
                load, 0, 0, z
            )
            delta_sigma = stress_result.sigma_z

            # 弹性沉降公式
            E = layer.compression_modulus * 1000  # 转换为kPa
            nu = poisson_ratio

            # 简化计算：使用平均应力和层厚度
            ds = (delta_sigma * layer.thickness * (1 - nu**2)) / E

            layer_settlements[layer.name] = ds
            total_settlement += ds

        logger.debug(f"瞬时沉降计算完成: {total_settlement*1000:.2f}mm")

        return ImmediateSettlementResult(
            total=total_settlement,
            layer_settlements=layer_settlements,
            method="elastic"
        )

    def compute_consolidation_settlement_layersum(
        self,
        ground: GroundProfile,
        load: DistributedLoad,
        influence_depth: Optional[float] = None
    ) -> SettlementResult:
        """
        分层总和法计算固结沉降

        S = Σ(Δσ * H / Es)

        参数:
            ground: 地基剖面
            load: 分布荷载
            influence_depth: 影响深度 (m)，None则自动计算

        返回:
            SettlementResult: 沉降计算结果
        """
        # 确定影响深度
        if influence_depth is None:
            influence_depth = self.load_calc.compute_influence_depth(load, 0.1)
            influence_depth = max(influence_depth, 10.0)

        total_settlement = 0.0
        layer_settlements = {}

        for layer in ground.layers:
            # 检查是否在影响深度内
            if layer.depth > influence_depth:
                continue

            # 计算层内有效部分
            effective_bottom = min(layer.bottom_depth, influence_depth)
            effective_thickness = effective_bottom - layer.depth

            if effective_thickness <= 0:
                continue

            # 层中点深度
            z = (layer.depth + effective_bottom) / 2

            # 计算附加应力
            stress_result = self.load_calc.compute_stress_at_point(load, 0, 0, z)
            delta_sigma = stress_result.sigma_z

            # 计算沉降
            if layer.compression_modulus is not None:
                # 使用压缩模量
                ds = (delta_sigma / (layer.compression_modulus * 1000)) * effective_thickness
            elif layer.compression_index is not None and layer.void_ratio is not None:
                # 使用e-logp关系
                e0 = layer.void_ratio
                Cc = layer.compression_index
                Cs = layer.swelling_index or Cc / 5
                pc = layer.preconsolidation_pressure

                # 初始有效应力
                p0 = ground.compute_initial_stress(z)

                if pc is not None and p0 < pc:
                    # 超固结土
                    if p0 + delta_sigma <= pc:
                        # 仍在回弹曲线上
                        ds = (Cs * effective_thickness / (1 + e0)) * np.log10((p0 + delta_sigma) / p0)
                    else:
                        # 跨越先期固结压力
                        ds = (Cs * effective_thickness / (1 + e0)) * np.log10(pc / p0)
                        ds += (Cc * effective_thickness / (1 + e0)) * np.log10((p0 + delta_sigma) / pc)
                else:
                    # 正常固结土
                    ds = (Cc * effective_thickness / (1 + e0)) * np.log10((p0 + delta_sigma) / p0)
            else:
                # 使用经验值
                ds = 0.01 * effective_thickness * delta_sigma / 100

            layer_settlements[layer.name] = ds
            total_settlement += ds

        logger.debug(
            f"分层总和法沉降: {total_settlement*1000:.2f}mm, "
            f"影响深度: {influence_depth:.1f}m"
        )

        return SettlementResult(
            total_settlement=total_settlement,
            consolidation_settlement=total_settlement,
            layer_settlements=layer_settlements,
            calculation_method="分层总和法"
        )

    def compute_secondary_settlement(
        self,
        primary_settlement: float,
        C_alpha: float,
        e0: float,
        t1: float,
        t2: float
    ) -> float:
        """
        计算次固结沉降

        Ss = (Cα * H / (1 + e0)) * log10(t2/t1)

        参数:
            primary_settlement: 主固结沉降 (m)
            C_alpha: 次固结系数
            e0: 初始孔隙比
            t1: 主固结完成时间 (days)
            t2: 预测时间 (days)

        返回:
            次固结沉降 (m)
        """
        if t2 <= t1 or t1 <= 0:
            return 0.0

        # 从主固结沉降估算土层等效厚度
        # 假设平均压缩模量5MPa
        H_equiv = primary_settlement * 5000 / 50  # 粗略估算

        Ss = (C_alpha * H_equiv / (1 + e0)) * np.log10(t2 / t1)

        return Ss

    def compute_total_settlement(
        self,
        ground: GroundProfile,
        load: DistributedLoad,
        prediction_time: float = 365 * 10,
        include_immediate: bool = True,
        include_secondary: bool = True
    ) -> SettlementResult:
        """
        计算总沉降

        参数:
            ground: 地基剖面
            load: 分布荷载
            prediction_time: 预测时间 (days)
            include_immediate: 是否包含瞬时沉降
            include_secondary: 是否包含次固结沉降

        返回:
            SettlementResult: 总沉降结果
        """
        # 瞬时沉降
        immediate = 0.0
        if include_immediate:
            imm_result = self.compute_immediate_settlement(ground, load)
            immediate = imm_result.total

        # 主固结沉降
        consol_result = self.compute_consolidation_settlement_layersum(ground, load)
        consolidation = consol_result.consolidation_settlement

        # 固结时程
        time_result = self.consolidation.compute_time_settlement(
            layers=ground.layers,
            additional_stress=load.intensity,
            total_time=prediction_time
        )

        # 次固结沉降
        secondary = 0.0
        if include_secondary and prediction_time > time_result.t90:
            # 假设次固结系数为Cc的2%
            C_alpha = 0.02 * 0.3  # 假设Cc=0.3
            e0 = 1.0  # 假设初始孔隙比

            secondary = self.compute_secondary_settlement(
                primary_settlement=consolidation,
                C_alpha=C_alpha,
                e0=e0,
                t1=time_result.t90,
                t2=prediction_time
            )

        total = immediate + consolidation + secondary

        # 创建沉降时程数据
        time_settlement = TimeSettlementData(
            times=time_result.times,
            settlements=immediate + time_result.settlements + secondary * time_result.degrees / 100,
            construction_end_time=30  # 假设施工期30天
        )

        logger.info(
            f"总沉降计算完成: 瞬时={immediate*1000:.1f}mm, "
            f"主固结={consolidation*1000:.1f}mm, "
            f"次固结={secondary*1000:.1f}mm, "
            f"总计={total*1000:.1f}mm"
        )

        return SettlementResult(
            total_settlement=total,
            immediate_settlement=immediate,
            consolidation_settlement=consolidation,
            secondary_settlement=secondary,
            layer_settlements=consol_result.layer_settlements,
            time_settlement=time_settlement,
            calculation_method="综合法（分层总和法+Terzaghi固结理论）"
        )

    def predict_hyperbolic(
        self,
        times: np.ndarray,
        settlements: np.ndarray,
        prediction_time: float
    ) -> Tuple[float, PredictionParameters]:
        """
        双曲线法沉降预测

        t/S = a + b*t，最终沉降 S∞ = 1/b

        参数:
            times: 观测时间数组 (days)
            settlements: 观测沉降数组 (m)
            prediction_time: 预测时间 (days)

        返回:
            (预测沉降, 拟合参数)
        """
        # 去除零值
        mask = settlements > 0
        t = times[mask]
        s = settlements[mask]

        if len(t) < 3:
            raise ValueError("有效数据点不足，至少需要3个")

        # 线性拟合 t/S = a + b*t
        y = t / s
        coeffs = np.polyfit(t, y, 1)
        b, a = coeffs

        # 最终沉降
        s_inf = 1 / b if b > 0 else s[-1] * 2

        # 计算R²
        y_pred = a + b * t
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # 预测沉降
        s_pred = prediction_time / (a + b * prediction_time)

        params = PredictionParameters(
            method="hyperbolic",
            a=a,
            b=b,
            s_inf=s_inf,
            r_squared=r_squared
        )

        logger.debug(
            f"双曲线预测: S∞={s_inf*1000:.1f}mm, "
            f"a={a:.4f}, b={b:.4f}, R²={r_squared:.4f}"
        )

        return s_pred, params

    def predict_exponential(
        self,
        times: np.ndarray,
        settlements: np.ndarray,
        prediction_time: float
    ) -> Tuple[float, PredictionParameters]:
        """
        指数曲线法沉降预测

        S = S∞ * (1 - exp(-α*t))

        参数:
            times: 观测时间数组 (days)
            settlements: 观测沉降数组 (m)
            prediction_time: 预测时间 (days)

        返回:
            (预测沉降, 拟合参数)
        """
        # 目标函数
        def residual(params, t, s):
            s_inf, alpha = params
            s_pred = s_inf * (1 - np.exp(-alpha * t))
            return s - s_pred

        # 初始猜测
        s_max = np.max(settlements)
        alpha_init = 0.01

        try:
            from scipy.optimize import least_squares
            result = least_squares(
                residual,
                [s_max * 1.5, alpha_init],
                args=(times, settlements),
                bounds=([s_max, 1e-6], [s_max * 10, 1])
            )
            s_inf, alpha = result.x

            # 计算R²
            s_pred = s_inf * (1 - np.exp(-alpha * times))
            ss_res = np.sum((settlements - s_pred) ** 2)
            ss_tot = np.sum((settlements - np.mean(settlements)) ** 2)
            r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        except Exception:
            s_inf = s_max * 1.5
            alpha = 0.01
            r_squared = 0

        # 预测沉降
        s_pred = s_inf * (1 - np.exp(-alpha * prediction_time))

        params = PredictionParameters(
            method="exponential",
            alpha=alpha,
            beta=s_inf,
            s_inf=s_inf,
            r_squared=r_squared
        )

        return s_pred, params

    def predict_asaoka(
        self,
        times: np.ndarray,
        settlements: np.ndarray,
        delta_t: float = 30
    ) -> Tuple[float, PredictionParameters]:
        """
        Asaoka法沉降预测

        S(n) = β0 + β1 * S(n-1)
        S∞ = β0 / (1 - β1)

        参数:
            times: 观测时间数组 (days)
            settlements: 观测沉降数组 (m)
            delta_t: 时间间隔 (days)

        返回:
            (最终沉降, 拟合参数)
        """
        # 插值到等间距时间点
        n_points = int((times[-1] - times[0]) / delta_t) + 1
        t_interp = np.linspace(times[0], times[-1], n_points)
        s_interp = np.interp(t_interp, times, settlements)

        if len(s_interp) < 4:
            raise ValueError("数据点不足")

        # 构建Asaoka图数据
        s_n = s_interp[1:]   # S(n)
        s_n1 = s_interp[:-1]  # S(n-1)

        # 线性拟合
        coeffs = np.polyfit(s_n1, s_n, 1)
        beta1, beta0 = coeffs

        # 最终沉降
        if beta1 < 1:
            s_inf = beta0 / (1 - beta1)
        else:
            s_inf = s_interp[-1] * 2

        # 计算R²
        s_pred = beta0 + beta1 * s_n1
        ss_res = np.sum((s_n - s_pred) ** 2)
        ss_tot = np.sum((s_n - np.mean(s_n)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        params = PredictionParameters(
            method="asaoka",
            a=beta0,
            b=beta1,
            s_inf=s_inf,
            r_squared=r_squared
        )

        logger.debug(
            f"Asaoka预测: S∞={s_inf*1000:.1f}mm, "
            f"β0={beta0:.6f}, β1={beta1:.4f}, R²={r_squared:.4f}"
        )

        return s_inf, params

    def compute_post_construction_settlement(
        self,
        result: SettlementResult,
        construction_time: float = 30
    ) -> float:
        """
        计算工后沉降

        参数:
            result: 沉降计算结果
            construction_time: 施工期 (days)

        返回:
            工后沉降 (m)
        """
        if result.time_settlement is None:
            # 估算：假设施工期完成20%固结
            return result.consolidation_settlement * 0.8 + result.secondary_settlement

        ts = result.time_settlement
        ts.construction_end_time = construction_time

        return ts.get_post_construction_settlement()

    def generate_report(
        self,
        result: SettlementResult,
        format: str = "text"
    ) -> str:
        """
        生成沉降计算报告

        参数:
            result: 沉降计算结果
            format: 报告格式

        返回:
            报告文本
        """
        lines = []

        lines.append("=" * 60)
        lines.append("沉降计算报告")
        lines.append("=" * 60)
        lines.append("")

        lines.append("【沉降计算结果】")
        lines.append(f"计算方法: {result.calculation_method}")
        lines.append("")
        lines.append(f"瞬时沉降: {result.immediate_settlement*1000:.2f} mm")
        lines.append(f"主固结沉降: {result.consolidation_settlement*1000:.2f} mm")
        lines.append(f"次固结沉降: {result.secondary_settlement*1000:.2f} mm")
        lines.append("-" * 40)
        lines.append(f"总沉降量: {result.total_settlement*1000:.2f} mm")
        lines.append("")

        if result.layer_settlements:
            lines.append("【分层沉降】")
            lines.append("-" * 40)
            for layer_name, settlement in result.layer_settlements.items():
                lines.append(f"  {layer_name}: {settlement*1000:.2f} mm")
            lines.append("")

        if result.time_settlement:
            ts = result.time_settlement
            lines.append("【沉降时程】")
            lines.append(f"施工期: {ts.construction_end_time:.0f} 天")
            lines.append(f"最终沉降: {ts.get_final_settlement()*1000:.2f} mm")
            lines.append(f"工后沉降: {ts.get_post_construction_settlement()*1000:.2f} mm")
            lines.append("")

        if result.notes:
            lines.append("【备注】")
            lines.append(result.notes)

        return "\n".join(lines)
