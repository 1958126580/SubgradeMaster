"""
沉降预测数据模型
================

本模块定义沉降预测相关的数据模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field
import numpy as np


class SoilType(str, Enum):
    """土类枚举"""
    SAND = "sand"
    SILT = "silt"
    CLAY = "clay"
    SOFT_SOIL = "soft_soil"
    GRAVEL = "gravel"
    ROCK = "rock"


class ConsolidationType(str, Enum):
    """固结类型"""
    NORMALLY_CONSOLIDATED = "normally_consolidated"  # 正常固结
    OVER_CONSOLIDATED = "over_consolidated"          # 超固结
    UNDER_CONSOLIDATED = "under_consolidated"        # 欠固结


class SoilLayer(BaseModel):
    """
    土层模型

    属性:
        name: 土层名称
        depth: 层顶深度 (m)
        thickness: 层厚度 (m)
        soil_type: 土类
        unit_weight: 重度 (kN/m³)
        void_ratio: 孔隙比
        compression_index: 压缩指数 Cc
        swelling_index: 回弹指数 Cs
        compression_modulus: 压缩模量 Es (MPa)
        permeability: 渗透系数 (m/s)
        cv: 固结系数 (m²/s)
        preconsolidation_pressure: 先期固结压力 (kPa)
        water_content: 含水率 (%)
    """
    name: str = Field(description="土层名称")
    depth: float = Field(ge=0, description="层顶深度 (m)")
    thickness: float = Field(gt=0, description="层厚度 (m)")
    soil_type: SoilType = Field(default=SoilType.CLAY, description="土类")

    # 物理参数
    unit_weight: float = Field(default=18.0, gt=0, description="重度 (kN/m³)")
    void_ratio: float = Field(default=1.0, gt=0, description="孔隙比")
    water_content: Optional[float] = Field(default=None, ge=0, description="含水率 (%)")

    # 压缩参数
    compression_index: Optional[float] = Field(default=None, ge=0, description="压缩指数 Cc")
    swelling_index: Optional[float] = Field(default=None, ge=0, description="回弹指数 Cs")
    compression_modulus: Optional[float] = Field(default=None, gt=0, description="压缩模量 Es (MPa)")

    # 固结参数
    permeability: Optional[float] = Field(default=None, gt=0, description="渗透系数 (m/s)")
    cv: Optional[float] = Field(default=None, gt=0, description="固结系数 (m²/s)")
    preconsolidation_pressure: Optional[float] = Field(default=None, gt=0, description="先期固结压力 (kPa)")

    # 强度参数
    cohesion: Optional[float] = Field(default=None, ge=0, description="粘聚力 (kPa)")
    friction_angle: Optional[float] = Field(default=None, ge=0, le=90, description="内摩擦角 (°)")

    @property
    def bottom_depth(self) -> float:
        """层底深度 (m)"""
        return self.depth + self.thickness

    @property
    def mid_depth(self) -> float:
        """层中点深度 (m)"""
        return self.depth + self.thickness / 2

    def get_consolidation_type(self, current_stress: float) -> ConsolidationType:
        """
        判断固结状态

        参数:
            current_stress: 当前有效应力 (kPa)

        返回:
            固结类型
        """
        if self.preconsolidation_pressure is None:
            return ConsolidationType.NORMALLY_CONSOLIDATED

        if current_stress < self.preconsolidation_pressure * 0.95:
            return ConsolidationType.OVER_CONSOLIDATED
        elif current_stress > self.preconsolidation_pressure * 1.05:
            return ConsolidationType.UNDER_CONSOLIDATED
        else:
            return ConsolidationType.NORMALLY_CONSOLIDATED


@dataclass
class SettlementResult:
    """
    沉降计算结果

    属性:
        total_settlement: 总沉降量 (m)
        immediate_settlement: 瞬时沉降 (m)
        consolidation_settlement: 主固结沉降 (m)
        secondary_settlement: 次固结沉降 (m)
        layer_settlements: 各层沉降量
        time_settlement: 沉降时程数据
        calculation_method: 计算方法
        notes: 备注
    """
    total_settlement: float
    immediate_settlement: float = 0.0
    consolidation_settlement: float = 0.0
    secondary_settlement: float = 0.0
    layer_settlements: Dict[str, float] = field(default_factory=dict)
    time_settlement: Optional["TimeSettlementData"] = None
    calculation_method: str = ""
    notes: str = ""

    def to_mm(self) -> float:
        """总沉降量（毫米）"""
        return self.total_settlement * 1000

    def get_post_construction_settlement(self) -> float:
        """工后沉降（m）"""
        return self.consolidation_settlement * 0.1 + self.secondary_settlement


@dataclass
class ConsolidationResult:
    """
    固结分析结果

    属性:
        times: 时间数组 (days)
        settlements: 沉降数组 (m)
        degrees: 固结度数组 (%)
        pore_pressures: 超静孔压数组 (kPa)
        final_settlement: 最终沉降 (m)
        t50: 50%固结时间 (days)
        t90: 90%固结时间 (days)
    """
    times: np.ndarray
    settlements: np.ndarray
    degrees: np.ndarray
    pore_pressures: Optional[np.ndarray] = None
    final_settlement: float = 0.0
    t50: float = 0.0
    t90: float = 0.0

    def get_settlement_at_time(self, t: float) -> float:
        """
        获取指定时间的沉降量

        参数:
            t: 时间 (days)

        返回:
            沉降量 (m)
        """
        return float(np.interp(t, self.times, self.settlements))

    def get_degree_at_time(self, t: float) -> float:
        """
        获取指定时间的固结度

        参数:
            t: 时间 (days)

        返回:
            固结度 (%)
        """
        return float(np.interp(t, self.times, self.degrees))


@dataclass
class TimeSettlementData:
    """
    沉降时程数据

    属性:
        times: 时间数组 (days)
        settlements: 沉降数组 (m)
        rates: 沉降速率数组 (mm/d)
        construction_end_time: 施工结束时间 (days)
        prediction_method: 预测方法
    """
    times: np.ndarray
    settlements: np.ndarray
    rates: Optional[np.ndarray] = None
    construction_end_time: float = 0.0
    prediction_method: str = ""

    def __post_init__(self):
        if self.rates is None and len(self.times) > 1:
            # 计算沉降速率
            dt = np.diff(self.times)
            ds = np.diff(self.settlements) * 1000  # 转换为mm
            self.rates = np.concatenate([[0], ds / dt])

    def get_final_settlement(self) -> float:
        """获取最终沉降 (m)"""
        return float(self.settlements[-1])

    def get_post_construction_settlement(self) -> float:
        """获取工后沉降 (m)"""
        if self.construction_end_time <= 0:
            return 0.0

        s_end = float(np.interp(self.construction_end_time, self.times, self.settlements))
        s_final = self.get_final_settlement()
        return s_final - s_end


@dataclass
class PredictionParameters:
    """
    沉降预测参数

    属性:
        method: 预测方法 (hyperbolic/exponential/asaoka)
        a, b: 双曲线法参数
        alpha, beta: 指数法参数
        s_inf: 最终沉降预测值 (m)
        r_squared: 拟合决定系数
    """
    method: str
    a: Optional[float] = None
    b: Optional[float] = None
    alpha: Optional[float] = None
    beta: Optional[float] = None
    s_inf: float = 0.0
    r_squared: float = 0.0


class GroundProfile(BaseModel):
    """
    地基剖面模型

    属性:
        name: 剖面名称
        layers: 土层列表
        water_table_depth: 地下水位深度 (m)
        ground_elevation: 地面标高 (m)
    """
    name: str = Field(default="默认剖面", description="剖面名称")
    layers: List[SoilLayer] = Field(default_factory=list, description="土层列表")
    water_table_depth: float = Field(default=0.0, ge=0, description="地下水位深度 (m)")
    ground_elevation: float = Field(default=0.0, description="地面标高 (m)")

    def get_layer_at_depth(self, depth: float) -> Optional[SoilLayer]:
        """
        获取指定深度的土层

        参数:
            depth: 深度 (m)

        返回:
            土层对象
        """
        for layer in self.layers:
            if layer.depth <= depth < layer.bottom_depth:
                return layer
        return None

    def get_total_depth(self) -> float:
        """获取总深度 (m)"""
        if not self.layers:
            return 0.0
        return max(layer.bottom_depth for layer in self.layers)

    def compute_initial_stress(self, depth: float) -> float:
        """
        计算初始有效应力

        参数:
            depth: 深度 (m)

        返回:
            有效应力 (kPa)
        """
        stress = 0.0
        current_depth = 0.0

        for layer in sorted(self.layers, key=lambda x: x.depth):
            if layer.depth >= depth:
                break

            layer_top = max(layer.depth, current_depth)
            layer_bottom = min(layer.bottom_depth, depth)
            layer_thickness = layer_bottom - layer_top

            if layer_thickness > 0:
                # 判断是否在水位以下
                if layer_bottom <= self.water_table_depth:
                    # 水位以上，使用天然重度
                    stress += layer.unit_weight * layer_thickness
                elif layer_top >= self.water_table_depth:
                    # 水位以下，使用浮重度
                    buoyant_weight = layer.unit_weight - 9.81
                    stress += buoyant_weight * layer_thickness
                else:
                    # 跨越水位
                    above_water = self.water_table_depth - layer_top
                    below_water = layer_bottom - self.water_table_depth
                    buoyant_weight = layer.unit_weight - 9.81
                    stress += (layer.unit_weight * above_water +
                              buoyant_weight * below_water)

            current_depth = layer.bottom_depth

        return stress

    def add_layer(self, layer: SoilLayer) -> None:
        """添加土层"""
        self.layers.append(layer)
        self.layers.sort(key=lambda x: x.depth)
