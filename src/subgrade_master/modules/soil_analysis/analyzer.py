"""
土工试验综合分析器
==================

本模块提供土工试验数据的综合分析功能，整合物理性质、力学性质、
压实分析和土体分类等模块。

主要功能:
    - 土样综合分析
    - 批量数据处理
    - 分析报告生成
    - 参数推荐

使用示例:
    >>> from subgrade_master.modules.soil_analysis import SoilAnalyzer
    >>> analyzer = SoilAnalyzer()
    >>> result = analyzer.comprehensive_analysis(sample)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.validators import DataValidator
from subgrade_master.core.parallel import ParallelExecutor, get_parallel_executor
from subgrade_master.modules.soil_analysis.models import (
    SoilSample,
    GrainSizeData,
    CompactionTestResult,
    ShearTestResult,
    ConsolidationTestResult,
    TriaxialTestResult,
    SoilType,
)
from subgrade_master.modules.soil_analysis.physical import (
    PhysicalProperties,
    PhaseRelations,
    AtterbergLimits,
    GradationParameters,
)
from subgrade_master.modules.soil_analysis.mechanical import (
    MechanicalProperties,
    MohrCoulombParameters,
    ConsolidationParameters,
    BearingCapacityResult,
)
from subgrade_master.modules.soil_analysis.compaction import (
    CompactionAnalysis,
    CompactionCurveResult,
    CompactionQualityResult,
    CompactionStatistics,
)
from subgrade_master.modules.soil_analysis.classification import (
    SoilClassifier,
    ClassificationResult,
    USCSGroup,
    ChinaSoilGroup,
)


@dataclass
class ComprehensiveAnalysisResult:
    """
    综合分析结果

    属性:
        sample: 土样信息
        phase_relations: 三相关系
        atterberg_limits: 界限含水率
        gradation: 级配参数
        classification: 土体分类
        strength_parameters: 强度参数
        consolidation_parameters: 固结参数
        compaction: 压实参数
        bearing_capacity: 承载力
        recommendations: 工程建议
        analysis_time: 分析时间
    """
    sample: SoilSample
    phase_relations: Optional[PhaseRelations] = None
    atterberg_limits: Optional[AtterbergLimits] = None
    gradation: Optional[GradationParameters] = None
    classification: Optional[ClassificationResult] = None
    strength_parameters: Optional[MohrCoulombParameters] = None
    consolidation_parameters: Optional[ConsolidationParameters] = None
    compaction: Optional[CompactionCurveResult] = None
    bearing_capacity: Optional[BearingCapacityResult] = None
    recommendations: Dict[str, str] = None
    analysis_time: datetime = None

    def __post_init__(self):
        if self.recommendations is None:
            self.recommendations = {}
        if self.analysis_time is None:
            self.analysis_time = datetime.now()


@dataclass
class ParameterEstimation:
    """
    参数估算结果

    属性:
        parameter: 参数名称
        estimated_value: 估算值
        confidence: 置信度 (0-1)
        method: 估算方法
        reference: 参考依据
    """
    parameter: str
    estimated_value: float
    confidence: float
    method: str
    reference: str


class SoilAnalyzer:
    """
    土工试验综合分析器

    整合所有土工分析功能的主类。

    属性:
        physical: 物理性质分析器
        mechanical: 力学性质分析器
        compaction: 压实分析器
        classifier: 土体分类器
        validator: 数据验证器
        parallel: 并行执行器

    方法:
        comprehensive_analysis: 综合分析
        analyze_sample: 分析单个土样
        batch_analyze: 批量分析
        estimate_parameters: 参数估算
        generate_report: 生成报告

    使用示例:
        >>> analyzer = SoilAnalyzer()
        >>> sample = SoilSample(
        ...     sample_id="S001",
        ...     natural_water_content=25.0,
        ...     natural_density=1.85,
        ...     specific_gravity=2.70,
        ...     liquid_limit=45.0,
        ...     plastic_limit=22.0
        ... )
        >>> result = analyzer.comprehensive_analysis(sample)
    """

    def __init__(
        self,
        engine: Optional[ComputeEngine] = None,
        parallel: Optional[ParallelExecutor] = None
    ):
        """
        初始化土工分析器

        参数:
            engine: 计算引擎实例（可选）
            parallel: 并行执行器（可选）
        """
        self.engine = engine or get_compute_engine()
        self.parallel = parallel or get_parallel_executor()
        self.validator = DataValidator()

        # 初始化子分析器
        self.physical = PhysicalProperties(self.engine)
        self.mechanical = MechanicalProperties(self.engine)
        self.compaction = CompactionAnalysis(self.engine)
        self.classifier = SoilClassifier()

        logger.info("土工分析器已初始化")

    def comprehensive_analysis(
        self,
        sample: SoilSample,
        grain_size: Optional[GrainSizeData] = None,
        shear_test: Optional[ShearTestResult] = None,
        consolidation_test: Optional[ConsolidationTestResult] = None,
        compaction_test: Optional[CompactionTestResult] = None,
        foundation_params: Optional[Dict[str, float]] = None
    ) -> ComprehensiveAnalysisResult:
        """
        综合分析土样

        参数:
            sample: 土样基本信息
            grain_size: 颗粒级配数据（可选）
            shear_test: 剪切试验结果（可选）
            consolidation_test: 固结试验结果（可选）
            compaction_test: 击实试验结果（可选）
            foundation_params: 基础参数（可选），用于承载力计算

        返回:
            ComprehensiveAnalysisResult: 综合分析结果
        """
        logger.info(f"开始综合分析土样: {sample.sample_id}")

        result = ComprehensiveAnalysisResult(sample=sample)

        # 1. 三相关系分析
        if (sample.natural_water_content is not None and
            sample.natural_density is not None and
            sample.specific_gravity is not None):
            result.phase_relations = self.physical.compute_phase_relations(
                water_content=sample.natural_water_content,
                natural_density=sample.natural_density,
                specific_gravity=sample.specific_gravity
            )

        # 2. 界限含水率分析
        if sample.liquid_limit is not None and sample.plastic_limit is not None:
            clay_fraction = None
            if grain_size is not None:
                # 估算粘粒含量
                clay_fraction = self._estimate_clay_fraction(grain_size)

            result.atterberg_limits = self.physical.compute_atterberg_limits(
                liquid_limit=sample.liquid_limit,
                plastic_limit=sample.plastic_limit,
                natural_water_content=sample.natural_water_content,
                clay_fraction=clay_fraction
            )

        # 3. 颗粒级配分析
        if grain_size is not None:
            result.gradation = self.physical.analyze_grain_size(
                sieve_sizes=grain_size.sieve_sizes,
                passing_percentages=grain_size.passing_percentages
            )

        # 4. 土体分类
        if grain_size is not None or (sample.liquid_limit is not None and sample.plastic_limit is not None):
            result.classification = self._classify_soil(sample, grain_size, result.gradation)

        # 5. 强度参数分析
        if shear_test is not None:
            result.strength_parameters = self.mechanical.fit_mohr_coulomb(
                normal_stresses=shear_test.normal_stresses,
                shear_stresses=shear_test.shear_stresses
            )

        # 6. 固结参数分析
        if consolidation_test is not None:
            initial_stress = None
            if result.phase_relations is not None and sample.depth is not None:
                # 估算有效应力
                initial_stress = sample.depth * (result.phase_relations.dry_unit_weight or 18)

            result.consolidation_parameters = self.mechanical.analyze_consolidation(
                pressures=consolidation_test.pressures,
                void_ratios=consolidation_test.void_ratios,
                initial_stress=initial_stress
            )

        # 7. 压实分析
        if compaction_test is not None:
            result.compaction = self.compaction.fit_compaction_curve(
                water_contents=compaction_test.water_contents,
                dry_densities=compaction_test.dry_densities,
                specific_gravity=sample.specific_gravity or 2.70
            )

        # 8. 承载力计算
        if result.strength_parameters is not None and foundation_params is not None:
            result.bearing_capacity = self.mechanical.compute_bearing_capacity(
                cohesion=result.strength_parameters.cohesion,
                friction_angle=result.strength_parameters.friction_angle,
                foundation_width=foundation_params.get("width", 1.0),
                foundation_depth=foundation_params.get("depth", 1.0),
                unit_weight=result.phase_relations.dry_unit_weight if result.phase_relations else 18.0,
                safety_factor=foundation_params.get("safety_factor", 3.0)
            )

        # 9. 生成工程建议
        result.recommendations = self._generate_recommendations(result)

        logger.info(f"土样 {sample.sample_id} 分析完成")

        return result

    def _estimate_clay_fraction(self, grain_size: GrainSizeData) -> Optional[float]:
        """估算粘粒含量"""
        sizes = np.array(grain_size.sieve_sizes)
        percentages = np.array(grain_size.passing_percentages)

        # 粘粒界限 0.005mm
        clay_limit = 0.005

        if sizes.min() > clay_limit:
            return None

        # 插值估算
        from scipy.interpolate import interp1d
        interp_func = interp1d(sizes, percentages, bounds_error=False, fill_value="extrapolate")
        clay_fraction = float(interp_func(clay_limit))

        return max(0, min(100, clay_fraction))

    def _classify_soil(
        self,
        sample: SoilSample,
        grain_size: Optional[GrainSizeData],
        gradation: Optional[GradationParameters]
    ) -> ClassificationResult:
        """土体分类"""
        # 提取颗粒组成
        gravel_content = 0.0
        sand_content = 0.0
        silt_content = 0.0
        clay_content = 0.0

        if grain_size is not None:
            sizes = np.array(grain_size.sieve_sizes)
            percentages = np.array(grain_size.passing_percentages)

            from scipy.interpolate import interp1d
            interp_func = interp1d(sizes, percentages, bounds_error=False, fill_value="extrapolate")

            # 计算各粒组含量
            p_4_75 = float(interp_func(4.75))  # 砾石界限
            p_0_075 = float(interp_func(0.075))  # 细粒界限
            p_0_005 = float(interp_func(0.005)) if sizes.min() <= 0.005 else 0  # 粘粒界限

            gravel_content = 100 - p_4_75
            sand_content = p_4_75 - p_0_075
            silt_content = p_0_075 - p_0_005
            clay_content = p_0_005

        return self.classifier.classify_all(
            gravel_content=gravel_content,
            sand_content=sand_content,
            silt_content=silt_content,
            clay_content=clay_content,
            liquid_limit=sample.liquid_limit,
            plasticity_index=sample.plasticity_index,
            cu=gradation.cu if gradation else None,
            cc=gradation.cc if gradation else None
        )

    def _generate_recommendations(
        self,
        result: ComprehensiveAnalysisResult
    ) -> Dict[str, str]:
        """生成工程建议"""
        recommendations = {}

        # 基于分类的建议
        if result.classification is not None:
            recommendations.update(result.classification.engineering_properties)

        # 基于液性指数的建议
        if result.atterberg_limits is not None and result.atterberg_limits.liquidity_index is not None:
            il = result.atterberg_limits.liquidity_index
            if il < 0:
                recommendations["状态评价"] = "硬塑状态，强度较高"
            elif il < 0.25:
                recommendations["状态评价"] = "硬塑状态"
            elif il < 0.5:
                recommendations["状态评价"] = "可塑状态"
            elif il < 0.75:
                recommendations["状态评价"] = "软塑状态，需注意变形"
            elif il < 1.0:
                recommendations["状态评价"] = "软塑状态，强度较低"
            else:
                recommendations["状态评价"] = "流塑状态，不宜直接使用"

        # 基于压实参数的建议
        if result.compaction is not None:
            opt_w = result.compaction.optimum_water_content
            recommendations["施工建议"] = f"建议施工含水率控制在{opt_w-2:.1f}%~{opt_w+2:.1f}%范围内"

        # 基于承载力的建议
        if result.bearing_capacity is not None:
            qa = result.bearing_capacity.allowable_capacity
            recommendations["承载力"] = f"地基容许承载力为{qa:.0f}kPa"

        return recommendations

    def estimate_parameters(
        self,
        sample: SoilSample,
        target_parameters: List[str]
    ) -> List[ParameterEstimation]:
        """
        参数估算

        根据已知参数估算未知参数。

        参数:
            sample: 土样信息
            target_parameters: 需要估算的参数列表

        返回:
            ParameterEstimation列表
        """
        estimations = []

        for param in target_parameters:
            estimation = self._estimate_single_parameter(sample, param)
            if estimation is not None:
                estimations.append(estimation)

        return estimations

    def _estimate_single_parameter(
        self,
        sample: SoilSample,
        parameter: str
    ) -> Optional[ParameterEstimation]:
        """估算单个参数"""

        # 根据塑性指数估算粘聚力和内摩擦角
        if parameter == "cohesion" and sample.plasticity_index is not None:
            # 经验公式: c ≈ 2 * Ip (kPa)
            c = sample.plasticity_index * 2
            return ParameterEstimation(
                parameter="cohesion",
                estimated_value=c,
                confidence=0.6,
                method="经验公式",
                reference="c ≈ 2 * Ip"
            )

        if parameter == "friction_angle" and sample.plasticity_index is not None:
            # 经验公式: φ ≈ 35 - 0.5 * Ip (°)
            phi = 35 - 0.5 * sample.plasticity_index
            phi = max(5, min(40, phi))  # 限制范围
            return ParameterEstimation(
                parameter="friction_angle",
                estimated_value=phi,
                confidence=0.5,
                method="经验公式",
                reference="φ ≈ 35 - 0.5 * Ip"
            )

        # 根据孔隙比估算压缩模量
        if parameter == "compression_modulus" and sample.void_ratio is not None:
            # 经验公式: Es ≈ 2.5 / e (MPa)
            Es = 2.5 / sample.void_ratio
            return ParameterEstimation(
                parameter="compression_modulus",
                estimated_value=Es,
                confidence=0.4,
                method="经验公式",
                reference="Es ≈ 2.5 / e"
            )

        return None

    def batch_analyze(
        self,
        samples: List[SoilSample],
        parallel: bool = True
    ) -> List[ComprehensiveAnalysisResult]:
        """
        批量分析土样

        参数:
            samples: 土样列表
            parallel: 是否并行处理

        返回:
            分析结果列表
        """
        logger.info(f"开始批量分析 {len(samples)} 个土样")

        if parallel and len(samples) > 1:
            results = self.parallel.map(self.comprehensive_analysis, samples)
        else:
            results = [self.comprehensive_analysis(s) for s in samples]

        logger.info(f"批量分析完成")

        return results

    def generate_report(
        self,
        result: ComprehensiveAnalysisResult,
        format: str = "text"
    ) -> str:
        """
        生成分析报告

        参数:
            result: 分析结果
            format: 报告格式 (text/html/markdown)

        返回:
            报告文本
        """
        lines = []

        # 标题
        lines.append("=" * 60)
        lines.append("土工试验分析报告")
        lines.append("=" * 60)
        lines.append("")

        # 土样信息
        lines.append("【土样信息】")
        lines.append(f"  样品编号: {result.sample.sample_id}")
        lines.append(f"  工程名称: {result.sample.project_name or '未填写'}")
        lines.append(f"  采样位置: {result.sample.location or '未填写'}")
        lines.append(f"  采样深度: {result.sample.depth or 0:.2f} m")
        lines.append("")

        # 三相关系
        if result.phase_relations is not None:
            pr = result.phase_relations
            lines.append("【三相关系】")
            lines.append(f"  孔隙比 e: {pr.void_ratio:.3f}")
            lines.append(f"  孔隙率 n: {pr.porosity:.1f} %")
            lines.append(f"  饱和度 Sr: {pr.saturation_degree:.1f} %")
            lines.append(f"  干密度 ρd: {pr.dry_density:.3f} g/cm³")
            lines.append(f"  干重度 γd: {pr.dry_unit_weight:.2f} kN/m³")
            lines.append("")

        # 界限含水率
        if result.atterberg_limits is not None:
            al = result.atterberg_limits
            lines.append("【界限含水率】")
            lines.append(f"  液限 wL: {al.liquid_limit:.1f} %")
            lines.append(f"  塑限 wP: {al.plastic_limit:.1f} %")
            lines.append(f"  塑性指数 Ip: {al.plasticity_index:.1f}")
            if al.liquidity_index is not None:
                lines.append(f"  液性指数 IL: {al.liquidity_index:.2f}")
            lines.append("")

        # 土体分类
        if result.classification is not None:
            cl = result.classification
            lines.append("【土体分类】")
            if cl.uscs_group is not None:
                lines.append(f"  USCS分类: {cl.uscs_group.value} - {cl.uscs_name}")
            if cl.aashto_group is not None:
                lines.append(f"  AASHTO分类: {cl.aashto_group.value} (GI={cl.group_index})")
            if cl.china_group is not None:
                lines.append(f"  中国分类: {cl.china_group.value}")
            lines.append(f"  描述: {cl.description}")
            lines.append("")

        # 强度参数
        if result.strength_parameters is not None:
            sp = result.strength_parameters
            lines.append("【强度参数】")
            lines.append(f"  粘聚力 c: {sp.cohesion:.1f} kPa")
            lines.append(f"  内摩擦角 φ: {sp.friction_angle:.1f}°")
            lines.append(f"  拟合R²: {sp.r_squared:.4f}")
            lines.append("")

        # 固结参数
        if result.consolidation_parameters is not None:
            cp = result.consolidation_parameters
            lines.append("【固结参数】")
            lines.append(f"  压缩指数 Cc: {cp.compression_index:.3f}")
            lines.append(f"  回弹指数 Cs: {cp.swelling_index:.3f}")
            lines.append(f"  先期固结压力 pc: {cp.preconsolidation_pressure:.1f} kPa")
            if cp.over_consolidation_ratio is not None:
                lines.append(f"  超固结比 OCR: {cp.over_consolidation_ratio:.2f}")
            lines.append("")

        # 压实参数
        if result.compaction is not None:
            co = result.compaction
            lines.append("【压实参数】")
            lines.append(f"  最大干密度 ρd_max: {co.max_dry_density:.3f} g/cm³")
            lines.append(f"  最优含水率 wopt: {co.optimum_water_content:.1f} %")
            lines.append(f"  拟合R²: {co.r_squared:.4f}")
            lines.append("")

        # 承载力
        if result.bearing_capacity is not None:
            bc = result.bearing_capacity
            lines.append("【承载力】")
            lines.append(f"  极限承载力 qu: {bc.ultimate_capacity:.1f} kPa")
            lines.append(f"  容许承载力 qa: {bc.allowable_capacity:.1f} kPa")
            lines.append(f"  安全系数: {bc.safety_factor:.1f}")
            lines.append(f"  破坏模式: {bc.failure_mode}")
            lines.append("")

        # 工程建议
        if result.recommendations:
            lines.append("【工程建议】")
            for key, value in result.recommendations.items():
                lines.append(f"  {key}: {value}")
            lines.append("")

        # 分析时间
        lines.append("-" * 60)
        lines.append(f"分析时间: {result.analysis_time.strftime('%Y-%m-%d %H:%M:%S')}")

        return "\n".join(lines)
