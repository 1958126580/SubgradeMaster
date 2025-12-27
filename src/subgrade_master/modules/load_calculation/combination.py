"""
荷载组合模块
============

本模块提供荷载组合功能，按照规范要求进行荷载效应组合。

组合类型:
    1. 基本组合（承载能力极限状态）
    2. 标准组合（正常使用极限状态）
    3. 频遇组合
    4. 准永久组合

参考规范:
    - GB 50068-2018 建筑结构可靠性设计统一标准
    - JTG D60-2015 公路桥涵设计通用规范
    - JTG D30-2015 公路路基设计规范
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np
from loguru import logger

from subgrade_master.modules.load_calculation.models import (
    LoadType,
    LoadCategory,
    LoadCase,
    LoadCombination,
    PointLoad,
    DistributedLoad,
    VehicleLoad,
)


class CombinationType(str, Enum):
    """
    组合类型枚举

    ULTIMATE: 承载能力极限状态
    SERVICEABILITY: 正常使用极限状态
    FREQUENT: 频遇组合
    QUASI_PERMANENT: 准永久组合
    """
    ULTIMATE = "ultimate"
    SERVICEABILITY = "serviceability"
    FREQUENT = "frequent"
    QUASI_PERMANENT = "quasi_permanent"


@dataclass
class LoadFactor:
    """
    荷载分项系数

    属性:
        dead_favorable: 恒载有利组合系数
        dead_unfavorable: 恒载不利组合系数
        live: 活载分项系数
        temperature: 温度作用分项系数
        wind: 风荷载分项系数
        earthquake: 地震作用分项系数
    """
    dead_favorable: float = 1.0
    dead_unfavorable: float = 1.35
    live: float = 1.4
    temperature: float = 1.4
    wind: float = 1.4
    earthquake: float = 1.3


@dataclass
class CombinationFactor:
    """
    组合值系数

    属性:
        vehicle: 车辆荷载组合系数
        train: 列车荷载组合系数
        pedestrian: 人群荷载组合系数
        temperature: 温度作用组合系数
        wind: 风荷载组合系数
    """
    vehicle: float = 0.7
    train: float = 0.8
    pedestrian: float = 0.6
    temperature: float = 0.8
    wind: float = 0.6


@dataclass
class FrequentFactor:
    """
    频遇值系数
    """
    vehicle: float = 0.7
    train: float = 0.8
    pedestrian: float = 0.5
    temperature: float = 0.6
    wind: float = 0.4


@dataclass
class QuasiPermanentFactor:
    """
    准永久值系数
    """
    vehicle: float = 0.4
    train: float = 0.5
    pedestrian: float = 0.3
    temperature: float = 0.5
    wind: float = 0.0


@dataclass
class CombinationResult:
    """
    荷载组合结果

    属性:
        name: 组合名称
        combination_type: 组合类型
        total_load: 组合后总荷载 (kN)
        components: 各分项荷载
        is_critical: 是否为控制工况
        description: 组合描述
    """
    name: str
    combination_type: CombinationType
    total_load: float
    components: Dict[str, float] = field(default_factory=dict)
    is_critical: bool = False
    description: str = ""


class LoadCombiner:
    """
    荷载组合器

    按规范要求进行荷载组合计算。

    属性:
        load_factors: 荷载分项系数
        combination_factors: 组合值系数
        frequent_factors: 频遇值系数
        quasi_permanent_factors: 准永久值系数

    方法:
        ultimate_combination: 承载能力极限状态组合
        serviceability_combination: 正常使用极限状态组合
        find_critical_combination: 查找控制组合
        generate_all_combinations: 生成所有组合

    使用示例:
        >>> combiner = LoadCombiner()
        >>> result = combiner.ultimate_combination(load_cases)
    """

    def __init__(
        self,
        load_factors: Optional[LoadFactor] = None,
        combination_factors: Optional[CombinationFactor] = None,
        frequent_factors: Optional[FrequentFactor] = None,
        quasi_permanent_factors: Optional[QuasiPermanentFactor] = None
    ):
        """
        初始化荷载组合器

        参数:
            load_factors: 荷载分项系数
            combination_factors: 组合值系数
            frequent_factors: 频遇值系数
            quasi_permanent_factors: 准永久值系数
        """
        self.load_factors = load_factors or LoadFactor()
        self.combination_factors = combination_factors or CombinationFactor()
        self.frequent_factors = frequent_factors or FrequentFactor()
        self.quasi_permanent_factors = quasi_permanent_factors or QuasiPermanentFactor()

        logger.debug("荷载组合器已初始化")

    def _get_load_category(self, load_type: LoadType) -> LoadCategory:
        """获取荷载分类"""
        permanent_types = [LoadType.DEAD, LoadType.EARTH_PRESSURE, LoadType.WATER_PRESSURE, LoadType.PRESTRESS]
        accidental_types = [LoadType.EARTHQUAKE, LoadType.IMPACT]

        if load_type in permanent_types:
            return LoadCategory.PERMANENT
        elif load_type in accidental_types:
            return LoadCategory.ACCIDENTAL
        else:
            return LoadCategory.VARIABLE

    def ultimate_combination(
        self,
        load_cases: List[LoadCase],
        include_favorable: bool = False
    ) -> List[CombinationResult]:
        """
        承载能力极限状态组合

        Sd = γG * SGk + γQ1 * SQ1k + Σ(γQi * ψci * SQik)

        参数:
            load_cases: 荷载工况列表
            include_favorable: 是否包含有利组合

        返回:
            CombinationResult列表
        """
        results = []

        # 分离永久荷载和可变荷载
        permanent_cases = []
        variable_cases = []

        for case in load_cases:
            # 简化判断：根据名称或荷载类型
            is_permanent = any(
                pl.load_type in [LoadType.DEAD, LoadType.EARTH_PRESSURE, LoadType.WATER_PRESSURE]
                for pl in case.point_loads
            ) or any(
                dl.load_type in [LoadType.DEAD, LoadType.EARTH_PRESSURE, LoadType.WATER_PRESSURE]
                for dl in case.distributed_loads
            )

            if is_permanent or "dead" in case.name.lower() or "恒载" in case.name:
                permanent_cases.append(case)
            else:
                variable_cases.append(case)

        if not variable_cases:
            # 只有永久荷载
            total = sum(
                case.total_vertical_load * self.load_factors.dead_unfavorable
                for case in permanent_cases
            )
            results.append(CombinationResult(
                name="仅永久荷载",
                combination_type=CombinationType.ULTIMATE,
                total_load=total,
                description="仅考虑永久荷载的组合"
            ))
            return results

        # 生成组合：每个可变荷载作为主导荷载
        for i, main_case in enumerate(variable_cases):
            # 永久荷载
            permanent_load = sum(
                case.total_vertical_load * self.load_factors.dead_unfavorable
                for case in permanent_cases
            )

            # 主导可变荷载
            main_load = main_case.total_vertical_load * self.load_factors.live

            # 其他可变荷载（组合值）
            other_load = 0.0
            for j, other_case in enumerate(variable_cases):
                if j != i:
                    # 根据荷载类型选择组合系数
                    psi_c = self.combination_factors.vehicle  # 默认
                    other_load += other_case.total_vertical_load * self.load_factors.live * psi_c

            total = permanent_load + main_load + other_load

            results.append(CombinationResult(
                name=f"组合{i+1}: {main_case.name}为主导",
                combination_type=CombinationType.ULTIMATE,
                total_load=total,
                components={
                    "permanent": permanent_load,
                    "main_variable": main_load,
                    "other_variable": other_load,
                },
                description=f"以{main_case.name}作为主导可变荷载的承载能力极限状态组合"
            ))

        # 标记控制工况
        if results:
            max_idx = np.argmax([r.total_load for r in results])
            results[max_idx].is_critical = True

        return results

    def serviceability_combination(
        self,
        load_cases: List[LoadCase],
        combination_type: str = "standard"
    ) -> CombinationResult:
        """
        正常使用极限状态组合

        标准组合: Sd = SGk + SQ1k + Σ(ψci * SQik)
        频遇组合: Sd = SGk + ψf1 * SQ1k + Σ(ψqi * SQik)
        准永久组合: Sd = SGk + Σ(ψqi * SQik)

        参数:
            load_cases: 荷载工况列表
            combination_type: 组合类型 (standard/frequent/quasi_permanent)

        返回:
            CombinationResult
        """
        # 分离荷载
        permanent_cases = []
        variable_cases = []

        for case in load_cases:
            is_permanent = "dead" in case.name.lower() or "恒载" in case.name
            if is_permanent:
                permanent_cases.append(case)
            else:
                variable_cases.append(case)

        # 永久荷载（标准值）
        permanent_load = sum(case.total_vertical_load for case in permanent_cases)

        # 可变荷载
        variable_load = 0.0

        if combination_type == "standard":
            # 标准组合
            comb_type = CombinationType.SERVICEABILITY
            for i, case in enumerate(variable_cases):
                if i == 0:
                    variable_load += case.total_vertical_load
                else:
                    variable_load += case.total_vertical_load * self.combination_factors.vehicle

        elif combination_type == "frequent":
            # 频遇组合
            comb_type = CombinationType.FREQUENT
            for i, case in enumerate(variable_cases):
                if i == 0:
                    variable_load += case.total_vertical_load * self.frequent_factors.vehicle
                else:
                    variable_load += case.total_vertical_load * self.quasi_permanent_factors.vehicle

        else:  # quasi_permanent
            # 准永久组合
            comb_type = CombinationType.QUASI_PERMANENT
            for case in variable_cases:
                variable_load += case.total_vertical_load * self.quasi_permanent_factors.vehicle

        total = permanent_load + variable_load

        return CombinationResult(
            name=f"正常使用极限状态-{combination_type}",
            combination_type=comb_type,
            total_load=total,
            components={
                "permanent": permanent_load,
                "variable": variable_load,
            },
            description=f"{combination_type}组合"
        )

    def find_critical_combination(
        self,
        results: List[CombinationResult]
    ) -> CombinationResult:
        """
        查找控制组合

        参数:
            results: 组合结果列表

        返回:
            控制组合结果
        """
        if not results:
            raise ValueError("组合结果列表为空")

        max_idx = np.argmax([r.total_load for r in results])
        critical = results[max_idx]
        critical.is_critical = True

        return critical

    def generate_all_combinations(
        self,
        load_cases: List[LoadCase]
    ) -> Dict[CombinationType, List[CombinationResult]]:
        """
        生成所有类型的荷载组合

        参数:
            load_cases: 荷载工况列表

        返回:
            按组合类型分类的结果字典
        """
        all_results = {}

        # 承载能力极限状态
        all_results[CombinationType.ULTIMATE] = self.ultimate_combination(load_cases)

        # 正常使用极限状态
        all_results[CombinationType.SERVICEABILITY] = [
            self.serviceability_combination(load_cases, "standard")
        ]
        all_results[CombinationType.FREQUENT] = [
            self.serviceability_combination(load_cases, "frequent")
        ]
        all_results[CombinationType.QUASI_PERMANENT] = [
            self.serviceability_combination(load_cases, "quasi_permanent")
        ]

        logger.info(
            f"生成荷载组合完成: {sum(len(v) for v in all_results.values())}个组合"
        )

        return all_results

    def get_design_load(
        self,
        load_cases: List[LoadCase],
        limit_state: str = "ultimate"
    ) -> float:
        """
        获取设计荷载值

        参数:
            load_cases: 荷载工况列表
            limit_state: 极限状态 (ultimate/serviceability)

        返回:
            设计荷载值 (kN)
        """
        if limit_state == "ultimate":
            results = self.ultimate_combination(load_cases)
            critical = self.find_critical_combination(results)
            return critical.total_load
        else:
            result = self.serviceability_combination(load_cases, "standard")
            return result.total_load

    @staticmethod
    def create_dead_load_case(
        name: str,
        intensity: float,
        width: float,
        length: float
    ) -> LoadCase:
        """
        创建恒载工况

        参数:
            name: 工况名称
            intensity: 荷载强度 (kPa)
            width: 作用宽度 (m)
            length: 作用长度 (m)

        返回:
            LoadCase实例
        """
        load = DistributedLoad(
            name=name,
            load_type=LoadType.DEAD,
            intensity=intensity,
            width=width,
            length=length
        )

        return LoadCase(
            name=name,
            description=f"恒载工况: {intensity}kPa × {width}m × {length}m",
            distributed_loads=[load]
        )

    @staticmethod
    def create_vehicle_load_case(
        name: str,
        vehicle: VehicleLoad
    ) -> LoadCase:
        """
        创建车辆荷载工况

        参数:
            name: 工况名称
            vehicle: 车辆荷载

        返回:
            LoadCase实例
        """
        return LoadCase(
            name=name,
            description=f"车辆荷载工况: {vehicle.name}",
            vehicle_loads=[vehicle]
        )
