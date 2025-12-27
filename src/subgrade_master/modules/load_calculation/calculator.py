"""
荷载计算器主模块
================

本模块提供荷载计算的统一接口，整合应力计算和荷载组合功能。

使用示例:
    >>> from subgrade_master.modules.load_calculation import LoadCalculator
    >>> calc = LoadCalculator()
    >>> stress = calc.compute_stress_at_depth(load, depth=2.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.parallel import ParallelExecutor, get_parallel_executor
from subgrade_master.modules.load_calculation.models import (
    LoadType,
    PointLoad,
    DistributedLoad,
    VehicleLoad,
    TrainLoad,
    LoadCase,
    LoadCombination,
    StressResult,
    Position,
)
from subgrade_master.modules.load_calculation.stress import StressCalculator
from subgrade_master.modules.load_calculation.combination import (
    LoadCombiner,
    CombinationType,
    CombinationResult,
)


@dataclass
class LoadAnalysisResult:
    """
    荷载分析结果

    属性:
        total_load: 总荷载 (kN)
        stress_distribution: 应力分布
        influence_depth: 影响深度 (m)
        critical_combination: 控制组合
        stress_at_depths: 各深度处应力
    """
    total_load: float
    stress_distribution: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    influence_depth: float = 0.0
    critical_combination: Optional[CombinationResult] = None
    stress_at_depths: Dict[float, float] = None

    def __post_init__(self):
        if self.stress_at_depths is None:
            self.stress_at_depths = {}


class LoadCalculator:
    """
    荷载计算器

    提供荷载计算的统一接口，包括应力计算和荷载组合。

    属性:
        stress_calc: 应力计算器
        combiner: 荷载组合器
        engine: 计算引擎
        parallel: 并行执行器

    方法:
        compute_stress_at_point: 计算指定点应力
        compute_stress_at_depth: 计算指定深度应力分布
        compute_stress_profile: 计算应力剖面
        analyze_load_case: 分析荷载工况
        compute_additional_stress: 计算附加应力

    使用示例:
        >>> calc = LoadCalculator()
        >>> load = DistributedLoad(intensity=100, width=4, length=6)
        >>> stress = calc.compute_stress_at_point(load, x=0, y=0, z=2)
    """

    def __init__(
        self,
        engine: Optional[ComputeEngine] = None,
        parallel: Optional[ParallelExecutor] = None,
        poisson_ratio: float = 0.3
    ):
        """
        初始化荷载计算器

        参数:
            engine: 计算引擎
            parallel: 并行执行器
            poisson_ratio: 泊松比
        """
        self.engine = engine or get_compute_engine()
        self.parallel = parallel or get_parallel_executor()
        self.stress_calc = StressCalculator(self.engine, poisson_ratio)
        self.combiner = LoadCombiner()

        logger.info("荷载计算器已初始化")

    def compute_stress_at_point(
        self,
        load: Union[PointLoad, DistributedLoad, VehicleLoad],
        x: float,
        y: float,
        z: float
    ) -> StressResult:
        """
        计算指定点的应力

        参数:
            load: 荷载对象
            x: X坐标 (m)
            y: Y坐标 (m)
            z: 深度 (m)

        返回:
            StressResult: 应力结果
        """
        if isinstance(load, PointLoad):
            r = np.sqrt((x - load.x)**2 + (y - load.y)**2)
            return self.stress_calc.boussinesq_point_load(
                P=load.magnitude,
                r=r,
                z=z,
                x=x,
                y=y
            )

        elif isinstance(load, DistributedLoad):
            if load.shape == "rectangular":
                return self.stress_calc.rectangular_uniform_load(
                    q=load.intensity,
                    a=load.length / 2,
                    b=load.width / 2,
                    x=x - load.center_x,
                    y=y - load.center_y,
                    z=z
                )
            elif load.shape == "circular":
                r = np.sqrt((x - load.center_x)**2 + (y - load.center_y)**2)
                return self.stress_calc.circular_uniform_load(
                    q=load.intensity,
                    R=load.width / 2,
                    r=r,
                    z=z
                )
            else:  # strip
                return self.stress_calc.strip_load(
                    q=load.intensity,
                    B=load.width,
                    x=x - load.center_x,
                    z=z
                )

        elif isinstance(load, VehicleLoad):
            # 车辆荷载叠加
            wheel_positions = load.get_wheel_positions()
            stress_results = []

            for wx, wy, wl in wheel_positions:
                # 每个轮位作为分布荷载
                tire_pressure = load.get_tire_pressure()
                result = self.stress_calc.rectangular_uniform_load(
                    q=tire_pressure,
                    a=load.tire_length / 2,
                    b=load.tire_width / 2,
                    x=x - wx,
                    y=y - wy,
                    z=z
                )
                # 应用冲击系数
                result.sigma_z *= load.impact_factor
                stress_results.append(result)

            return self.stress_calc.superpose_stresses(stress_results)

        else:
            raise ValueError(f"不支持的荷载类型: {type(load)}")

    def compute_stress_at_depth(
        self,
        load: Union[DistributedLoad, VehicleLoad],
        depth: float,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        nx: int = 51,
        ny: int = 51
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算指定深度的应力分布

        参数:
            load: 分布荷载或车辆荷载
            depth: 深度 (m)
            x_range: X坐标范围
            y_range: Y坐标范围
            nx: X方向网格数
            ny: Y方向网格数

        返回:
            (X网格, Y网格, 应力分布)
        """
        # 自动确定计算范围
        if isinstance(load, DistributedLoad):
            if x_range is None:
                x_range = (load.center_x - load.length, load.center_x + load.length)
            if y_range is None:
                y_range = (load.center_y - load.width, load.center_y + load.width)
        else:
            if x_range is None:
                x_range = (-10, 10)
            if y_range is None:
                y_range = (-10, 10)

        x_arr = np.linspace(x_range[0], x_range[1], nx)
        y_arr = np.linspace(y_range[0], y_range[1], ny)

        X, Y = np.meshgrid(x_arr, y_arr)
        sigma_z = np.zeros_like(X)

        for i in range(ny):
            for j in range(nx):
                result = self.compute_stress_at_point(load, X[i, j], Y[i, j], depth)
                sigma_z[i, j] = result.sigma_z

        return X, Y, sigma_z

    def compute_stress_profile(
        self,
        load: Union[DistributedLoad, VehicleLoad],
        x: float = 0.0,
        y: float = 0.0,
        depths: Optional[List[float]] = None,
        max_depth: float = 20.0,
        n_points: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算应力随深度变化的剖面

        参数:
            load: 荷载对象
            x: X坐标 (m)
            y: Y坐标 (m)
            depths: 深度数组（可选）
            max_depth: 最大深度 (m)
            n_points: 计算点数

        返回:
            (深度数组, 应力数组)
        """
        if depths is None:
            depths = np.linspace(0.1, max_depth, n_points)
        else:
            depths = np.array(depths)

        stresses = np.zeros_like(depths)

        for i, z in enumerate(depths):
            result = self.compute_stress_at_point(load, x, y, z)
            stresses[i] = result.sigma_z

        return depths, stresses

    def compute_additional_stress(
        self,
        load: Union[DistributedLoad, VehicleLoad],
        layer_depths: List[float],
        layer_thicknesses: List[float]
    ) -> List[float]:
        """
        计算各土层的附加应力

        使用层中点应力表示该层的附加应力。

        参数:
            load: 荷载对象
            layer_depths: 各层顶面深度 (m)
            layer_thicknesses: 各层厚度 (m)

        返回:
            各层附加应力列表 (kPa)
        """
        additional_stresses = []

        for depth, thickness in zip(layer_depths, layer_thicknesses):
            # 层中点
            mid_depth = depth + thickness / 2

            # 计算中点应力
            result = self.compute_stress_at_point(load, 0, 0, mid_depth)
            additional_stresses.append(result.sigma_z)

        return additional_stresses

    def compute_influence_depth(
        self,
        load: DistributedLoad,
        threshold_ratio: float = 0.1
    ) -> float:
        """
        计算应力影响深度

        参数:
            load: 分布荷载
            threshold_ratio: 阈值比例

        返回:
            影响深度 (m)
        """
        return self.stress_calc.compute_influence_depth(load, threshold_ratio)

    def analyze_load_case(
        self,
        load_case: LoadCase,
        analysis_depths: Optional[List[float]] = None,
        compute_distribution: bool = False
    ) -> LoadAnalysisResult:
        """
        分析单个荷载工况

        参数:
            load_case: 荷载工况
            analysis_depths: 分析深度列表
            compute_distribution: 是否计算应力分布

        返回:
            LoadAnalysisResult: 分析结果
        """
        total_load = load_case.total_vertical_load

        # 默认分析深度
        if analysis_depths is None:
            analysis_depths = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]

        # 计算各深度处的应力
        stress_at_depths = {}

        # 汇总所有荷载
        all_loads = (
            load_case.point_loads +
            load_case.distributed_loads +
            load_case.vehicle_loads
        )

        for depth in analysis_depths:
            total_stress = 0.0
            for load in all_loads:
                if isinstance(load, (PointLoad, DistributedLoad, VehicleLoad)):
                    result = self.compute_stress_at_point(load, 0, 0, depth)
                    total_stress += result.sigma_z
            stress_at_depths[depth] = total_stress

        # 计算影响深度
        influence_depth = 0.0
        if load_case.distributed_loads:
            main_load = load_case.distributed_loads[0]
            influence_depth = self.compute_influence_depth(main_load)

        # 应力分布
        stress_distribution = None
        if compute_distribution and load_case.distributed_loads:
            main_load = load_case.distributed_loads[0]
            stress_distribution = self.stress_calc.compute_stress_field(
                main_load,
                x_range=(-10, 10),
                z_range=(0.1, 20),
                nx=50,
                nz=50
            )

        return LoadAnalysisResult(
            total_load=total_load,
            stress_distribution=stress_distribution,
            influence_depth=influence_depth,
            stress_at_depths=stress_at_depths
        )

    def analyze_multiple_load_cases(
        self,
        load_cases: List[LoadCase],
        generate_combinations: bool = True
    ) -> Dict[str, LoadAnalysisResult]:
        """
        分析多个荷载工况

        参数:
            load_cases: 荷载工况列表
            generate_combinations: 是否生成荷载组合

        返回:
            工况名称到分析结果的字典
        """
        results = {}

        # 分析各工况
        for case in load_cases:
            results[case.name] = self.analyze_load_case(case)

        # 生成组合
        if generate_combinations:
            combinations = self.combiner.generate_all_combinations(load_cases)

            for comb_type, comb_results in combinations.items():
                for comb_result in comb_results:
                    # 创建虚拟工况用于分析
                    results[comb_result.name] = LoadAnalysisResult(
                        total_load=comb_result.total_load,
                        critical_combination=comb_result
                    )

        return results

    def compute_pavement_stress(
        self,
        vehicle: VehicleLoad,
        pavement_modulus: float,
        pavement_thickness: float,
        subgrade_modulus: float
    ) -> Dict[str, float]:
        """
        计算路面应力

        使用弹性层状体系理论简化计算。

        参数:
            vehicle: 车辆荷载
            pavement_modulus: 路面模量 (MPa)
            pavement_thickness: 路面厚度 (m)
            subgrade_modulus: 路基模量 (MPa)

        返回:
            应力结果字典
        """
        # 轮胎接地压力
        tire_pressure = vehicle.get_tire_pressure()

        # 模量比
        E_ratio = pavement_modulus / subgrade_modulus

        # 等效半径
        contact_area = vehicle.tire_width * vehicle.tire_length
        equiv_radius = np.sqrt(contact_area / np.pi)

        # 相对刚度半径
        relative_stiffness = (pavement_modulus * pavement_thickness**3 /
                              (12 * subgrade_modulus)) ** 0.25

        # 路面底面弯拉应力（简化公式）
        sigma_bottom = 0.316 * tire_pressure * vehicle.impact_factor * (
            E_ratio ** 0.15 * (pavement_thickness / equiv_radius) ** (-0.7)
        )

        # 路基顶面压应力
        result = self.compute_stress_at_point(
            vehicle, 0, 0, pavement_thickness
        )
        sigma_subgrade = result.sigma_z

        # 路面顶面弯沉
        deflection = 1.5 * tire_pressure * equiv_radius / subgrade_modulus * (
            1 + 0.5 * (pavement_thickness / relative_stiffness) ** 2
        ) ** (-0.25)

        return {
            "pavement_bottom_stress": sigma_bottom,  # kPa
            "subgrade_top_stress": sigma_subgrade,    # kPa
            "surface_deflection": deflection * 1000,  # mm
            "tire_pressure": tire_pressure,           # kPa
        }

    def compute_railway_stress(
        self,
        train: TrainLoad,
        track_stiffness: float,
        subgrade_modulus: float
    ) -> Dict[str, float]:
        """
        计算铁路路基应力

        参数:
            train: 列车荷载
            track_stiffness: 轨道刚度 (kN/m/mm)
            subgrade_modulus: 路基模量 (MPa)

        返回:
            应力结果字典
        """
        # 等效线荷载
        q = train.equivalent_distributed_load

        # 轨道特征长度
        L = (4 * track_stiffness * 1000 / subgrade_modulus) ** 0.25

        # 轨枕底面动应力（考虑冲击）
        sigma_sleeper = q * train.impact_factor / (2 * L)

        # 路基顶面应力（深度0.5m处）
        sigma_subgrade = sigma_sleeper * np.exp(-0.5 / L) * np.cos(0.5 / L)

        return {
            "sleeper_bottom_stress": sigma_sleeper,   # kPa
            "subgrade_top_stress": sigma_subgrade,    # kPa
            "characteristic_length": L,               # m
        }

    def generate_report(
        self,
        result: LoadAnalysisResult,
        format: str = "text"
    ) -> str:
        """
        生成荷载分析报告

        参数:
            result: 分析结果
            format: 报告格式

        返回:
            报告文本
        """
        lines = []

        lines.append("=" * 60)
        lines.append("荷载分析报告")
        lines.append("=" * 60)
        lines.append("")

        lines.append(f"总荷载: {result.total_load:.2f} kN")
        lines.append(f"影响深度: {result.influence_depth:.2f} m")
        lines.append("")

        if result.stress_at_depths:
            lines.append("【应力分布】")
            lines.append("-" * 40)
            lines.append(f"{'深度(m)':<10} {'应力(kPa)':<15}")
            lines.append("-" * 40)
            for depth, stress in sorted(result.stress_at_depths.items()):
                lines.append(f"{depth:<10.2f} {stress:<15.2f}")
            lines.append("")

        if result.critical_combination:
            comb = result.critical_combination
            lines.append("【控制组合】")
            lines.append(f"组合名称: {comb.name}")
            lines.append(f"组合荷载: {comb.total_load:.2f} kN")
            lines.append(f"组合描述: {comb.description}")

        return "\n".join(lines)
