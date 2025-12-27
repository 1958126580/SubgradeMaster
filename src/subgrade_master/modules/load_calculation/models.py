"""
荷载数据模型
============

本模块定义荷载计算相关的数据模型。

模型列表:
    - LoadType: 荷载类型枚举
    - VehicleLoad: 车辆荷载
    - TrainLoad: 列车荷载
    - DistributedLoad: 分布荷载
    - PointLoad: 集中荷载
    - LoadCase: 荷载工况
    - LoadCombination: 荷载组合
    - StressResult: 应力计算结果
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field
import numpy as np


class LoadType(str, Enum):
    """
    荷载类型枚举

    定义工程中常见的荷载类型。
    """
    # 永久荷载
    DEAD = "dead"                   # 恒载/自重
    EARTH_PRESSURE = "earth"        # 土压力
    WATER_PRESSURE = "water"        # 水压力
    PRESTRESS = "prestress"         # 预应力

    # 可变荷载
    VEHICLE = "vehicle"             # 车辆荷载
    TRAIN = "train"                 # 列车荷载
    PEDESTRIAN = "pedestrian"       # 人群荷载
    TEMPERATURE = "temperature"     # 温度作用
    WIND = "wind"                   # 风荷载

    # 偶然荷载
    EARTHQUAKE = "earthquake"       # 地震作用
    IMPACT = "impact"               # 冲击荷载
    CONSTRUCTION = "construction"   # 施工荷载


class LoadCategory(str, Enum):
    """
    荷载分类枚举

    按作用性质分类。
    """
    PERMANENT = "permanent"     # 永久荷载
    VARIABLE = "variable"       # 可变荷载
    ACCIDENTAL = "accidental"   # 偶然荷载


@dataclass
class Position:
    """
    空间位置

    属性:
        x: X坐标 (m)
        y: Y坐标 (m)
        z: Z坐标/深度 (m)
    """
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def distance_to(self, other: "Position") -> float:
        """计算到另一点的距离"""
        return np.sqrt(
            (self.x - other.x) ** 2 +
            (self.y - other.y) ** 2 +
            (self.z - other.z) ** 2
        )


class PointLoad(BaseModel):
    """
    集中荷载模型

    属性:
        name: 荷载名称
        load_type: 荷载类型
        magnitude: 荷载大小 (kN)
        x: X坐标 (m)
        y: Y坐标 (m)
        z: 作用深度 (m)
        angle_x: 与X轴夹角 (°)
        angle_y: 与Y轴夹角 (°)
    """
    name: str = Field(default="P", description="荷载名称")
    load_type: LoadType = Field(default=LoadType.DEAD, description="荷载类型")
    magnitude: float = Field(description="荷载大小 (kN)")
    x: float = Field(default=0.0, description="X坐标 (m)")
    y: float = Field(default=0.0, description="Y坐标 (m)")
    z: float = Field(default=0.0, description="作用深度 (m)")
    angle_x: float = Field(default=0.0, description="与X轴夹角 (°)")
    angle_y: float = Field(default=0.0, description="与Y轴夹角 (°)")

    @property
    def position(self) -> Position:
        """获取荷载位置"""
        return Position(self.x, self.y, self.z)

    @property
    def vertical_component(self) -> float:
        """垂直分量 (kN)"""
        return self.magnitude * np.cos(np.radians(self.angle_x)) * np.cos(np.radians(self.angle_y))

    @property
    def horizontal_x_component(self) -> float:
        """水平X分量 (kN)"""
        return self.magnitude * np.sin(np.radians(self.angle_x))

    @property
    def horizontal_y_component(self) -> float:
        """水平Y分量 (kN)"""
        return self.magnitude * np.sin(np.radians(self.angle_y))


class DistributedLoad(BaseModel):
    """
    分布荷载模型

    属性:
        name: 荷载名称
        load_type: 荷载类型
        intensity: 荷载强度 (kPa)
        width: 作用宽度 (m)
        length: 作用长度 (m)
        center_x: 中心X坐标 (m)
        center_y: 中心Y坐标 (m)
        z: 作用深度 (m)
        shape: 作用区域形状 (rectangular/circular/strip)
    """
    name: str = Field(default="q", description="荷载名称")
    load_type: LoadType = Field(default=LoadType.DEAD, description="荷载类型")
    intensity: float = Field(description="荷载强度 (kPa)")
    width: float = Field(default=1.0, gt=0, description="作用宽度 (m)")
    length: float = Field(default=1.0, gt=0, description="作用长度 (m)")
    center_x: float = Field(default=0.0, description="中心X坐标 (m)")
    center_y: float = Field(default=0.0, description="中心Y坐标 (m)")
    z: float = Field(default=0.0, description="作用深度 (m)")
    shape: str = Field(default="rectangular", description="作用区域形状")

    @property
    def area(self) -> float:
        """作用面积 (m²)"""
        if self.shape == "circular":
            return np.pi * (self.width / 2) ** 2
        else:  # rectangular or strip
            return self.width * self.length

    @property
    def total_force(self) -> float:
        """总荷载 (kN)"""
        return self.intensity * self.area

    @property
    def center(self) -> Position:
        """中心位置"""
        return Position(self.center_x, self.center_y, self.z)


class VehicleLoad(BaseModel):
    """
    车辆荷载模型

    根据JTG D60-2015规定的公路车辆荷载。

    属性:
        name: 车辆名称
        load_class: 荷载等级 (highway-I/highway-II)
        axle_loads: 轴重列表 (kN)
        axle_spacings: 轴距列表 (m)
        wheel_spacing: 轮距 (m)
        tire_width: 轮胎接地宽度 (m)
        tire_length: 轮胎接地长度 (m)
        position_x: 车辆中心X坐标 (m)
        position_y: 车辆中心Y坐标 (m)
        impact_factor: 冲击系数
    """
    name: str = Field(default="标准车", description="车辆名称")
    load_class: str = Field(default="highway-I", description="荷载等级")
    axle_loads: List[float] = Field(description="轴重列表 (kN)")
    axle_spacings: List[float] = Field(description="轴距列表 (m)")
    wheel_spacing: float = Field(default=1.8, description="轮距 (m)")
    tire_width: float = Field(default=0.3, description="轮胎接地宽度 (m)")
    tire_length: float = Field(default=0.2, description="轮胎接地长度 (m)")
    position_x: float = Field(default=0.0, description="车辆位置X (m)")
    position_y: float = Field(default=0.0, description="车辆位置Y (m)")
    impact_factor: float = Field(default=1.0, ge=1.0, description="冲击系数")

    @property
    def total_weight(self) -> float:
        """车辆总重 (kN)"""
        return sum(self.axle_loads)

    @property
    def vehicle_length(self) -> float:
        """车辆长度 (m)"""
        return sum(self.axle_spacings)

    def get_wheel_positions(self) -> List[Tuple[float, float, float]]:
        """
        获取所有轮位位置和轮荷载

        返回:
            [(x, y, load), ...] 轮位坐标和荷载列表
        """
        positions = []
        half_spacing = self.wheel_spacing / 2

        # 从车头开始计算各轴位置
        x = self.position_x
        for i, axle_load in enumerate(self.axle_loads):
            wheel_load = axle_load / 2  # 单轮荷载

            # 左轮
            positions.append((x, self.position_y - half_spacing, wheel_load))
            # 右轮
            positions.append((x, self.position_y + half_spacing, wheel_load))

            # 移动到下一轴
            if i < len(self.axle_spacings):
                x += self.axle_spacings[i]

        return positions

    def get_tire_pressure(self, axle_index: int = 0) -> float:
        """
        计算轮胎接地压力

        参数:
            axle_index: 轴序号

        返回:
            轮胎接地压力 (kPa)
        """
        if axle_index >= len(self.axle_loads):
            axle_index = 0

        wheel_load = self.axle_loads[axle_index] / 2  # 单轮荷载 (kN)
        contact_area = self.tire_width * self.tire_length  # 接地面积 (m²)

        return wheel_load / contact_area  # kPa

    @classmethod
    def highway_class_i(cls, position_x: float = 0, position_y: float = 0) -> "VehicleLoad":
        """
        公路-I级标准车辆荷载

        参数:
            position_x: X坐标
            position_y: Y坐标

        返回:
            VehicleLoad实例
        """
        return cls(
            name="公路-I级",
            load_class="highway-I",
            axle_loads=[30, 2 * 120, 2 * 120],  # 前轴30kN，中后双联轴各2x120kN
            axle_spacings=[3.0, 1.4, 7.0, 1.4],
            wheel_spacing=1.8,
            tire_width=0.3,
            tire_length=0.2,
            position_x=position_x,
            position_y=position_y,
            impact_factor=1.3
        )

    @classmethod
    def highway_class_ii(cls, position_x: float = 0, position_y: float = 0) -> "VehicleLoad":
        """
        公路-II级标准车辆荷载

        参数:
            position_x: X坐标
            position_y: Y坐标

        返回:
            VehicleLoad实例
        """
        return cls(
            name="公路-II级",
            load_class="highway-II",
            axle_loads=[20, 2 * 80, 2 * 80],
            axle_spacings=[3.0, 1.4, 7.0, 1.4],
            wheel_spacing=1.8,
            tire_width=0.25,
            tire_length=0.18,
            position_x=position_x,
            position_y=position_y,
            impact_factor=1.25
        )


class TrainLoad(BaseModel):
    """
    列车荷载模型

    属性:
        name: 列车名称
        load_type: 荷载类型 (passenger/freight/high_speed)
        axle_load: 轴重 (kN)
        axle_count: 轴数
        axle_spacing: 轴距 (m)
        car_length: 车厢长度 (m)
        car_count: 车厢数
        distributed_load: 线荷载 (kN/m)
        position: 列车位置 (m)
        impact_factor: 冲击系数
    """
    name: str = Field(default="标准列车", description="列车名称")
    load_type: str = Field(default="passenger", description="荷载类型")
    axle_load: float = Field(description="轴重 (kN)")
    axle_count: int = Field(default=4, ge=2, description="单车轴数")
    axle_spacing: float = Field(default=2.5, description="轴距 (m)")
    car_length: float = Field(default=25.0, description="车厢长度 (m)")
    car_count: int = Field(default=8, ge=1, description="车厢数")
    distributed_load: Optional[float] = Field(default=None, description="线荷载 (kN/m)")
    position: float = Field(default=0.0, description="列车位置 (m)")
    impact_factor: float = Field(default=1.0, ge=1.0, description="冲击系数")

    @property
    def total_weight(self) -> float:
        """列车总重 (kN)"""
        return self.axle_load * self.axle_count * self.car_count

    @property
    def train_length(self) -> float:
        """列车总长度 (m)"""
        return self.car_length * self.car_count

    @property
    def equivalent_distributed_load(self) -> float:
        """等效线荷载 (kN/m)"""
        if self.distributed_load is not None:
            return self.distributed_load
        return self.total_weight / self.train_length

    @classmethod
    def standard_zk(cls, position: float = 0) -> "TrainLoad":
        """
        ZK活载（高速铁路客运专线）

        参数:
            position: 列车位置

        返回:
            TrainLoad实例
        """
        return cls(
            name="ZK活载",
            load_type="high_speed",
            axle_load=170,
            axle_count=4,
            axle_spacing=2.5,
            car_length=25.0,
            car_count=16,
            position=position,
            impact_factor=1.2
        )

    @classmethod
    def standard_zhk(cls, position: float = 0) -> "TrainLoad":
        """
        ZHK活载（重载铁路）

        参数:
            position: 列车位置

        返回:
            TrainLoad实例
        """
        return cls(
            name="ZHK活载",
            load_type="freight",
            axle_load=300,
            axle_count=4,
            axle_spacing=1.83,
            car_length=13.0,
            car_count=100,
            position=position,
            impact_factor=1.15
        )


class LoadCase(BaseModel):
    """
    荷载工况模型

    属性:
        name: 工况名称
        description: 工况描述
        point_loads: 集中荷载列表
        distributed_loads: 分布荷载列表
        vehicle_loads: 车辆荷载列表
        train_loads: 列车荷载列表
        factor: 荷载分项系数
    """
    name: str = Field(description="工况名称")
    description: str = Field(default="", description="工况描述")
    point_loads: List[PointLoad] = Field(default_factory=list, description="集中荷载列表")
    distributed_loads: List[DistributedLoad] = Field(default_factory=list, description="分布荷载列表")
    vehicle_loads: List[VehicleLoad] = Field(default_factory=list, description="车辆荷载列表")
    train_loads: List[TrainLoad] = Field(default_factory=list, description="列车荷载列表")
    factor: float = Field(default=1.0, description="荷载分项系数")

    @property
    def total_vertical_load(self) -> float:
        """总垂直荷载 (kN)"""
        total = 0.0

        # 集中荷载
        for pl in self.point_loads:
            total += pl.vertical_component

        # 分布荷载
        for dl in self.distributed_loads:
            total += dl.total_force

        # 车辆荷载
        for vl in self.vehicle_loads:
            total += vl.total_weight * vl.impact_factor

        # 列车荷载
        for tl in self.train_loads:
            total += tl.total_weight * tl.impact_factor

        return total * self.factor


class LoadCombination(BaseModel):
    """
    荷载组合模型

    属性:
        name: 组合名称
        combination_type: 组合类型 (basic/standard/frequent/quasi_permanent)
        load_cases: 荷载工况及其组合系数
        description: 组合描述
    """
    name: str = Field(description="组合名称")
    combination_type: str = Field(default="basic", description="组合类型")
    load_cases: Dict[str, Tuple[LoadCase, float]] = Field(
        default_factory=dict, description="荷载工况及组合系数"
    )
    description: str = Field(default="", description="组合描述")

    def add_load_case(self, case: LoadCase, combination_factor: float = 1.0) -> None:
        """
        添加荷载工况

        参数:
            case: 荷载工况
            combination_factor: 组合系数
        """
        self.load_cases[case.name] = (case, combination_factor)

    @property
    def combined_load(self) -> float:
        """组合后总荷载 (kN)"""
        total = 0.0
        for case, factor in self.load_cases.values():
            total += case.total_vertical_load * factor
        return total


@dataclass
class StressResult:
    """
    应力计算结果

    属性:
        position: 计算位置
        sigma_z: 竖向正应力 (kPa)
        sigma_x: 水平X向正应力 (kPa)
        sigma_y: 水平Y向正应力 (kPa)
        tau_xz: XZ平面剪应力 (kPa)
        tau_yz: YZ平面剪应力 (kPa)
        tau_xy: XY平面剪应力 (kPa)
        sigma_1: 最大主应力 (kPa)
        sigma_3: 最小主应力 (kPa)
        depth: 计算深度 (m)
    """
    position: Position
    sigma_z: float = 0.0
    sigma_x: float = 0.0
    sigma_y: float = 0.0
    tau_xz: float = 0.0
    tau_yz: float = 0.0
    tau_xy: float = 0.0
    sigma_1: float = 0.0
    sigma_3: float = 0.0
    depth: float = 0.0

    @property
    def mean_stress(self) -> float:
        """平均正应力 (kPa)"""
        return (self.sigma_x + self.sigma_y + self.sigma_z) / 3

    @property
    def deviatoric_stress(self) -> float:
        """偏应力 (kPa)"""
        return self.sigma_1 - self.sigma_3

    @property
    def octahedral_shear_stress(self) -> float:
        """八面体剪应力 (kPa)"""
        return np.sqrt(
            (self.sigma_x - self.sigma_y) ** 2 +
            (self.sigma_y - self.sigma_z) ** 2 +
            (self.sigma_z - self.sigma_x) ** 2 +
            6 * (self.tau_xy ** 2 + self.tau_yz ** 2 + self.tau_xz ** 2)
        ) / 3
