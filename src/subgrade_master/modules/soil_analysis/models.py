"""
土工试验数据模型
================

本模块定义土工试验相关的数据模型，用于存储和传递试验数据。

数据模型列表:
    - SoilSample: 土样基本信息
    - GrainSizeData: 颗粒级配数据
    - CompactionTestResult: 击实试验结果
    - ShearTestResult: 剪切试验结果
    - ConsolidationTestResult: 固结试验结果
    - TriaxialTestResult: 三轴试验结果
    - PermeabilityTestResult: 渗透试验结果
    - CBRTestResult: CBR试验结果

所有模型均基于Pydantic，支持数据验证和序列化。
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator
import numpy as np


class SoilType(str, Enum):
    """
    土类枚举

    定义标准土体类型，用于土体分类和参数推断。
    """
    GRAVEL = "gravel"           # 砾石/碎石
    SAND = "sand"               # 砂土
    SILT = "silt"               # 粉土
    CLAY = "clay"               # 粘土
    SOFT_SOIL = "soft_soil"     # 软土
    ORGANIC = "organic"         # 有机土
    ROCK = "rock"               # 岩石
    FILL = "fill"               # 填土
    LOESS = "loess"             # 黄土
    EXPANSIVE = "expansive"     # 膨胀土
    COLLAPSIBLE = "collapsible" # 湿陷性土
    FROZEN = "frozen"           # 冻土


class TestStandard(str, Enum):
    """
    试验规范标准

    定义支持的试验规范标准。
    """
    JTG_3430 = "JTG 3430-2020"     # 公路土工试验规程
    GB_50123 = "GB/T 50123-2019"   # 土工试验方法标准
    ASTM_D = "ASTM D"              # 美国材料试验学会标准
    EN_ISO = "EN ISO"              # 欧洲/国际标准


class SoilSample(BaseModel):
    """
    土样基本信息

    存储土样的基本物理信息和采样记录。

    属性:
        sample_id: 土样编号
        project_name: 工程名称
        location: 采样位置
        depth: 采样深度 (m)
        sampling_date: 采样日期
        soil_type: 土类
        description: 土样描述
        natural_water_content: 天然含水率 (%)
        natural_density: 天然密度 (g/cm³)
        specific_gravity: 土粒比重
        liquid_limit: 液限 (%)
        plastic_limit: 塑限 (%)
        metadata: 额外元数据
    """

    sample_id: str = Field(description="土样编号")
    project_name: str = Field(default="", description="工程名称")
    location: str = Field(default="", description="采样位置")
    depth: float = Field(default=0.0, ge=0, description="采样深度 (m)")
    sampling_date: Optional[datetime] = Field(default=None, description="采样日期")
    soil_type: Optional[SoilType] = Field(default=None, description="土类")
    description: str = Field(default="", description="土样描述")

    # 基本物理参数
    natural_water_content: Optional[float] = Field(
        default=None, ge=0, description="天然含水率 (%)"
    )
    natural_density: Optional[float] = Field(
        default=None, gt=0, description="天然密度 (g/cm³)"
    )
    specific_gravity: Optional[float] = Field(
        default=None, gt=1.0, le=3.5, description="土粒比重"
    )
    liquid_limit: Optional[float] = Field(
        default=None, ge=0, description="液限 (%)"
    )
    plastic_limit: Optional[float] = Field(
        default=None, ge=0, description="塑限 (%)"
    )

    # 元数据
    metadata: Dict[str, Any] = Field(default_factory=dict, description="额外元数据")

    @property
    def plasticity_index(self) -> Optional[float]:
        """
        计算塑性指数

        返回:
            塑性指数 Ip = wL - wP，如果数据不完整返回None
        """
        if self.liquid_limit is not None and self.plastic_limit is not None:
            return self.liquid_limit - self.plastic_limit
        return None

    @property
    def liquidity_index(self) -> Optional[float]:
        """
        计算液性指数

        返回:
            液性指数 IL = (w - wP) / (wL - wP)，如果数据不完整返回None
        """
        if (self.natural_water_content is not None and
            self.liquid_limit is not None and
            self.plastic_limit is not None):
            Ip = self.liquid_limit - self.plastic_limit
            if Ip > 0:
                return (self.natural_water_content - self.plastic_limit) / Ip
        return None

    @property
    def dry_density(self) -> Optional[float]:
        """
        计算干密度

        返回:
            干密度 ρd = ρ / (1 + w)，如果数据不完整返回None
        """
        if self.natural_density is not None and self.natural_water_content is not None:
            return self.natural_density / (1 + self.natural_water_content / 100)
        return None

    @property
    def void_ratio(self) -> Optional[float]:
        """
        计算孔隙比

        返回:
            孔隙比 e = Gs * ρw / ρd - 1，如果数据不完整返回None
        """
        if self.specific_gravity is not None and self.dry_density is not None:
            return self.specific_gravity / self.dry_density - 1
        return None

    @property
    def saturation_degree(self) -> Optional[float]:
        """
        计算饱和度

        返回:
            饱和度 Sr = w * Gs / e (%)，如果数据不完整返回None
        """
        if (self.natural_water_content is not None and
            self.specific_gravity is not None and
            self.void_ratio is not None and
            self.void_ratio > 0):
            return (self.natural_water_content / 100 * self.specific_gravity /
                    self.void_ratio * 100)
        return None


class GrainSizeData(BaseModel):
    """
    颗粒级配数据

    存储土体颗粒级配分析结果。

    属性:
        sample_id: 土样编号
        sieve_sizes: 筛孔尺寸数组 (mm)
        passing_percentages: 通过百分率数组 (%)
        test_method: 试验方法
        total_mass: 试验总质量 (g)
        fines_content: 细粒含量 (%)
    """

    sample_id: str = Field(description="土样编号")
    sieve_sizes: List[float] = Field(description="筛孔尺寸数组 (mm)")
    passing_percentages: List[float] = Field(description="通过百分率数组 (%)")
    test_method: str = Field(default="combined", description="试验方法")
    total_mass: Optional[float] = Field(default=None, gt=0, description="试验总质量 (g)")
    fines_content: Optional[float] = Field(default=None, ge=0, le=100, description="细粒含量 (%)")

    @field_validator("passing_percentages")
    @classmethod
    def validate_percentages(cls, v: List[float]) -> List[float]:
        """验证通过百分率在0-100范围内"""
        for p in v:
            if not 0 <= p <= 100:
                raise ValueError(f"通过百分率必须在0-100范围内: {p}")
        return v

    def get_d_value(self, percentage: float) -> Optional[float]:
        """
        获取特定通过百分率对应的粒径

        参数:
            percentage: 目标通过百分率 (%)

        返回:
            对应的粒径 (mm)，如果无法插值返回None
        """
        if not self.sieve_sizes or not self.passing_percentages:
            return None

        sizes = np.array(self.sieve_sizes)
        percentages = np.array(self.passing_percentages)

        # 排序（从小到大）
        sort_idx = np.argsort(sizes)
        sizes = sizes[sort_idx]
        percentages = percentages[sort_idx]

        # 插值
        if percentage < percentages.min() or percentage > percentages.max():
            return None

        return float(np.interp(percentage, percentages, sizes))

    @property
    def d10(self) -> Optional[float]:
        """有效粒径 D10 (mm)"""
        return self.get_d_value(10.0)

    @property
    def d30(self) -> Optional[float]:
        """D30粒径 (mm)"""
        return self.get_d_value(30.0)

    @property
    def d50(self) -> Optional[float]:
        """中值粒径 D50 (mm)"""
        return self.get_d_value(50.0)

    @property
    def d60(self) -> Optional[float]:
        """D60粒径 (mm)"""
        return self.get_d_value(60.0)

    @property
    def uniformity_coefficient(self) -> Optional[float]:
        """
        不均匀系数 Cu = D60/D10

        返回:
            不均匀系数
        """
        d10 = self.d10
        d60 = self.d60
        if d10 is not None and d60 is not None and d10 > 0:
            return d60 / d10
        return None

    @property
    def curvature_coefficient(self) -> Optional[float]:
        """
        曲率系数 Cc = (D30)²/(D10*D60)

        返回:
            曲率系数
        """
        d10 = self.d10
        d30 = self.d30
        d60 = self.d60
        if d10 is not None and d30 is not None and d60 is not None:
            if d10 > 0 and d60 > 0:
                return (d30 ** 2) / (d10 * d60)
        return None

    def is_well_graded(self) -> bool:
        """
        判断级配是否良好

        对于砂土: Cu >= 5, 1 <= Cc <= 3
        对于砾石: Cu >= 5, 1 <= Cc <= 3

        返回:
            是否为良好级配
        """
        cu = self.uniformity_coefficient
        cc = self.curvature_coefficient

        if cu is None or cc is None:
            return False

        return cu >= 5 and 1 <= cc <= 3


class CompactionTestResult(BaseModel):
    """
    击实试验结果

    存储标准击实或重型击实试验的结果数据。

    属性:
        sample_id: 土样编号
        test_type: 试验类型 (standard/modified)
        water_contents: 含水率数组 (%)
        dry_densities: 干密度数组 (g/cm³)
        max_dry_density: 最大干密度 (g/cm³)
        optimum_water_content: 最优含水率 (%)
        energy_level: 击实功 (kJ/m³)
    """

    sample_id: str = Field(description="土样编号")
    test_type: str = Field(default="standard", description="试验类型")
    water_contents: List[float] = Field(description="含水率数组 (%)")
    dry_densities: List[float] = Field(description="干密度数组 (g/cm³)")
    max_dry_density: Optional[float] = Field(default=None, gt=0, description="最大干密度")
    optimum_water_content: Optional[float] = Field(default=None, ge=0, description="最优含水率")
    energy_level: Optional[float] = Field(default=None, gt=0, description="击实功 (kJ/m³)")

    @field_validator("test_type")
    @classmethod
    def validate_test_type(cls, v: str) -> str:
        """验证试验类型"""
        valid_types = ["standard", "modified", "light", "heavy"]
        if v.lower() not in valid_types:
            raise ValueError(f"无效的试验类型: {v}，有效值: {valid_types}")
        return v.lower()

    def compute_compaction_degree(self, field_dry_density: float) -> float:
        """
        计算压实度

        参数:
            field_dry_density: 现场干密度 (g/cm³)

        返回:
            压实度 (%)
        """
        if self.max_dry_density is None or self.max_dry_density <= 0:
            raise ValueError("最大干密度未知或无效")

        return (field_dry_density / self.max_dry_density) * 100


class ShearTestResult(BaseModel):
    """
    剪切试验结果

    存储直接剪切试验或三轴试验的强度参数。

    属性:
        sample_id: 土样编号
        test_type: 试验类型 (direct/triaxial)
        drainage_condition: 排水条件 (UU/CU/CD)
        normal_stresses: 法向应力数组 (kPa)
        shear_stresses: 剪切应力数组 (kPa)
        cohesion: 粘聚力 c (kPa)
        friction_angle: 内摩擦角 φ (°)
        effective_cohesion: 有效粘聚力 c' (kPa)
        effective_friction_angle: 有效内摩擦角 φ' (°)
    """

    sample_id: str = Field(description="土样编号")
    test_type: str = Field(default="direct", description="试验类型")
    drainage_condition: str = Field(default="CU", description="排水条件")
    normal_stresses: List[float] = Field(description="法向应力数组 (kPa)")
    shear_stresses: List[float] = Field(description="剪切应力数组 (kPa)")
    cohesion: Optional[float] = Field(default=None, ge=0, description="粘聚力 c (kPa)")
    friction_angle: Optional[float] = Field(
        default=None, ge=0, le=90, description="内摩擦角 φ (°)"
    )
    effective_cohesion: Optional[float] = Field(
        default=None, ge=0, description="有效粘聚力 c' (kPa)"
    )
    effective_friction_angle: Optional[float] = Field(
        default=None, ge=0, le=90, description="有效内摩擦角 φ' (°)"
    )

    def predict_shear_strength(
        self,
        normal_stress: float,
        use_effective: bool = False
    ) -> float:
        """
        预测剪切强度

        使用Mohr-Coulomb准则: τ = c + σ·tan(φ)

        参数:
            normal_stress: 法向应力 (kPa)
            use_effective: 是否使用有效应力参数

        返回:
            预测的剪切强度 (kPa)
        """
        if use_effective:
            c = self.effective_cohesion
            phi = self.effective_friction_angle
        else:
            c = self.cohesion
            phi = self.friction_angle

        if c is None or phi is None:
            raise ValueError("强度参数未知")

        return c + normal_stress * np.tan(np.radians(phi))


class ConsolidationTestResult(BaseModel):
    """
    固结试验结果

    存储一维固结试验的结果数据。

    属性:
        sample_id: 土样编号
        initial_void_ratio: 初始孔隙比
        pressures: 压力等级数组 (kPa)
        void_ratios: 孔隙比数组
        cv_values: 固结系数数组 (cm²/s)
        compression_index: 压缩指数 Cc
        swelling_index: 回弹指数 Cs
        preconsolidation_pressure: 先期固结压力 (kPa)
        over_consolidation_ratio: 超固结比
    """

    sample_id: str = Field(description="土样编号")
    initial_void_ratio: float = Field(gt=0, description="初始孔隙比")
    pressures: List[float] = Field(description="压力等级数组 (kPa)")
    void_ratios: List[float] = Field(description="孔隙比数组")
    cv_values: Optional[List[float]] = Field(default=None, description="固结系数数组 (cm²/s)")
    compression_index: Optional[float] = Field(default=None, ge=0, description="压缩指数 Cc")
    swelling_index: Optional[float] = Field(default=None, ge=0, description="回弹指数 Cs")
    preconsolidation_pressure: Optional[float] = Field(
        default=None, gt=0, description="先期固结压力 (kPa)"
    )
    over_consolidation_ratio: Optional[float] = Field(
        default=None, ge=1.0, description="超固结比"
    )

    def compute_compression_modulus(
        self,
        p1: float,
        p2: float
    ) -> Optional[float]:
        """
        计算压缩模量

        Es = (1 + e0) / a * 1000，其中 a = (e1 - e2) / (p2 - p1)

        参数:
            p1: 压力下限 (kPa)
            p2: 压力上限 (kPa)

        返回:
            压缩模量 Es (MPa)
        """
        if not self.pressures or not self.void_ratios:
            return None

        pressures = np.array(self.pressures)
        void_ratios = np.array(self.void_ratios)

        # 插值获取对应压力的孔隙比
        e1 = np.interp(p1, pressures, void_ratios)
        e2 = np.interp(p2, pressures, void_ratios)

        if p2 <= p1:
            return None

        # 计算压缩系数 a
        a = (e1 - e2) / (p2 - p1)  # 1/kPa

        if a <= 0:
            return None

        # 计算压缩模量
        Es = (1 + self.initial_void_ratio) / a / 1000  # MPa

        return Es


class TriaxialTestResult(BaseModel):
    """
    三轴压缩试验结果

    存储三轴压缩试验的详细结果数据。

    属性:
        sample_id: 土样编号
        test_type: 试验类型 (UU/CU/CD)
        confining_pressures: 围压数组 (kPa)
        deviator_stresses: 偏差应力峰值数组 (kPa)
        pore_pressures: 孔隙水压力数组 (kPa)
        axial_strains: 轴向应变数组 (%)
        volume_strains: 体积应变数组 (%)
        cohesion: 粘聚力 (kPa)
        friction_angle: 内摩擦角 (°)
        effective_cohesion: 有效粘聚力 (kPa)
        effective_friction_angle: 有效内摩擦角 (°)
        pore_pressure_parameter_A: 孔压系数A
        pore_pressure_parameter_B: 孔压系数B
    """

    sample_id: str = Field(description="土样编号")
    test_type: str = Field(default="CU", description="试验类型")
    confining_pressures: List[float] = Field(description="围压数组 (kPa)")
    deviator_stresses: List[float] = Field(description="偏差应力峰值数组 (kPa)")
    pore_pressures: Optional[List[float]] = Field(default=None, description="孔隙水压力数组")
    axial_strains: Optional[List[float]] = Field(default=None, description="轴向应变数组 (%)")
    volume_strains: Optional[List[float]] = Field(default=None, description="体积应变数组 (%)")

    # 强度参数
    cohesion: Optional[float] = Field(default=None, ge=0, description="粘聚力 (kPa)")
    friction_angle: Optional[float] = Field(default=None, ge=0, le=90, description="内摩擦角 (°)")
    effective_cohesion: Optional[float] = Field(default=None, ge=0, description="有效粘聚力")
    effective_friction_angle: Optional[float] = Field(default=None, ge=0, le=90, description="有效内摩擦角")

    # 孔压参数
    pore_pressure_parameter_A: Optional[float] = Field(default=None, description="孔压系数A")
    pore_pressure_parameter_B: Optional[float] = Field(default=None, description="孔压系数B")

    def get_principal_stresses(self) -> List[Tuple[float, float]]:
        """
        计算主应力

        返回:
            (σ1, σ3) 主应力对列表
        """
        stresses = []
        for sigma3, q in zip(self.confining_pressures, self.deviator_stresses):
            sigma1 = sigma3 + q
            stresses.append((sigma1, sigma3))
        return stresses

    def get_effective_stresses(self) -> Optional[List[Tuple[float, float]]]:
        """
        计算有效主应力

        返回:
            (σ1', σ3') 有效主应力对列表
        """
        if self.pore_pressures is None:
            return None

        stresses = []
        for sigma3, q, u in zip(
            self.confining_pressures,
            self.deviator_stresses,
            self.pore_pressures
        ):
            sigma1 = sigma3 + q
            sigma1_eff = sigma1 - u
            sigma3_eff = sigma3 - u
            stresses.append((sigma1_eff, sigma3_eff))
        return stresses


class PermeabilityTestResult(BaseModel):
    """
    渗透试验结果

    存储渗透试验的结果数据。

    属性:
        sample_id: 土样编号
        test_method: 试验方法 (constant_head/falling_head)
        temperature: 试验温度 (°C)
        permeability_coefficient: 渗透系数 (cm/s)
        permeability_coefficient_20: 20°C标准渗透系数 (cm/s)
        void_ratio: 试验时孔隙比
        dry_density: 试验时干密度 (g/cm³)
    """

    sample_id: str = Field(description="土样编号")
    test_method: str = Field(default="constant_head", description="试验方法")
    temperature: float = Field(default=20.0, description="试验温度 (°C)")
    permeability_coefficient: float = Field(gt=0, description="渗透系数 (cm/s)")
    permeability_coefficient_20: Optional[float] = Field(
        default=None, gt=0, description="20°C标准渗透系数 (cm/s)"
    )
    void_ratio: Optional[float] = Field(default=None, gt=0, description="试验时孔隙比")
    dry_density: Optional[float] = Field(default=None, gt=0, description="试验时干密度")

    def convert_to_standard_temperature(self) -> float:
        """
        将渗透系数换算到20°C标准温度

        k20 = kT * (ηT / η20)

        返回:
            20°C标准渗透系数 (cm/s)
        """
        # 水的动力粘度比（近似公式）
        # η(T) / η(20) ≈ (20 + 273) / (T + 273) * exp(-0.0293 * (T - 20))
        ratio = np.exp(-0.0293 * (self.temperature - 20))
        return self.permeability_coefficient * ratio


class CBRTestResult(BaseModel):
    """
    CBR（加州承载比）试验结果

    存储CBR试验的结果数据。

    属性:
        sample_id: 土样编号
        compaction_level: 压实等级
        soaking_days: 浸水天数
        swell_ratio: 膨胀率 (%)
        penetration_loads: 贯入荷载数组 (kN)
        penetration_depths: 贯入深度数组 (mm)
        cbr_2_5mm: 2.5mm贯入CBR值 (%)
        cbr_5_0mm: 5.0mm贯入CBR值 (%)
        cbr_value: 设计CBR值 (%)
    """

    sample_id: str = Field(description="土样编号")
    compaction_level: int = Field(default=3, ge=1, le=5, description="压实等级")
    soaking_days: int = Field(default=4, ge=0, description="浸水天数")
    swell_ratio: Optional[float] = Field(default=None, ge=0, description="膨胀率 (%)")
    penetration_loads: List[float] = Field(description="贯入荷载数组 (kN)")
    penetration_depths: List[float] = Field(description="贯入深度数组 (mm)")
    cbr_2_5mm: Optional[float] = Field(default=None, ge=0, description="2.5mm贯入CBR值")
    cbr_5_0mm: Optional[float] = Field(default=None, ge=0, description="5.0mm贯入CBR值")
    cbr_value: Optional[float] = Field(default=None, ge=0, description="设计CBR值")

    def compute_cbr(self) -> Tuple[float, float]:
        """
        计算CBR值

        CBR = (贯入荷载 / 标准荷载) * 100%

        标准荷载:
            2.5mm贯入: 13.44 kN
            5.0mm贯入: 20.16 kN

        返回:
            (2.5mm CBR值, 5.0mm CBR值)
        """
        depths = np.array(self.penetration_depths)
        loads = np.array(self.penetration_loads)

        # 插值获取2.5mm和5.0mm处的荷载
        load_2_5 = float(np.interp(2.5, depths, loads))
        load_5_0 = float(np.interp(5.0, depths, loads))

        # 标准荷载
        standard_load_2_5 = 13.44  # kN
        standard_load_5_0 = 20.16  # kN

        # 计算CBR
        cbr_2_5 = (load_2_5 / standard_load_2_5) * 100
        cbr_5_0 = (load_5_0 / standard_load_5_0) * 100

        return cbr_2_5, cbr_5_0

    def get_design_cbr(self) -> float:
        """
        获取设计CBR值

        设计CBR取2.5mm和5.0mm中的较大值

        返回:
            设计CBR值 (%)
        """
        cbr_2_5, cbr_5_0 = self.compute_cbr()
        return max(cbr_2_5, cbr_5_0)
