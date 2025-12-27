"""
土工试验分析模块测试
====================

测试土样分析相关功能。
"""

import pytest
import numpy as np

from subgrade_master.modules.soil_analysis import (
    SoilAnalyzer,
    SoilSample,
    PhysicalProperties,
    MechanicalProperties,
    CompactionAnalysis,
    SoilClassifier,
)


class TestSoilSample:
    """土样数据类测试"""

    def test_create_sample(self, sample_soil_data):
        """测试创建土样"""
        sample = SoilSample(
            sample_id=sample_soil_data["sample_id"],
            natural_moisture=sample_soil_data["natural_moisture"],
            liquid_limit=sample_soil_data["liquid_limit"],
            plastic_limit=sample_soil_data["plastic_limit"],
            specific_gravity=sample_soil_data["specific_gravity"],
        )

        assert sample.sample_id == "S001"
        assert sample.natural_moisture == 28.5

    def test_plasticity_index(self, sample_soil_data):
        """测试塑性指数计算"""
        sample = SoilSample(
            sample_id=sample_soil_data["sample_id"],
            liquid_limit=sample_soil_data["liquid_limit"],
            plastic_limit=sample_soil_data["plastic_limit"],
        )

        assert sample.plasticity_index == pytest.approx(16.7, abs=0.1)

    def test_liquidity_index(self, sample_soil_data):
        """测试液性指数计算"""
        sample = SoilSample(
            sample_id=sample_soil_data["sample_id"],
            natural_moisture=sample_soil_data["natural_moisture"],
            liquid_limit=sample_soil_data["liquid_limit"],
            plastic_limit=sample_soil_data["plastic_limit"],
        )

        li = sample.liquidity_index
        assert li is not None
        # 液性指数 = (w - wp) / (wl - wp) = (28.5 - 21.5) / (38.2 - 21.5)
        assert li == pytest.approx(0.42, abs=0.1)


class TestPhysicalProperties:
    """物理性质分析测试"""

    def setup_method(self):
        """测试前初始化"""
        self.analyzer = PhysicalProperties()

    def test_compute_phase_relations(self):
        """测试三相关系计算"""
        result = self.analyzer.compute_phase_relations(
            moisture_content=25.0,
            dry_density=1.65,
            specific_gravity=2.70
        )

        assert "void_ratio" in result.__dict__
        assert "saturation" in result.__dict__
        assert "porosity" in result.__dict__

        # 验证孔隙比计算
        # e = Gs * ρw / ρd - 1
        expected_e = 2.70 * 1.0 / 1.65 - 1
        assert result.void_ratio == pytest.approx(expected_e, abs=0.01)

    def test_compute_atterberg_limits(self):
        """测试阿太堡界限分析"""
        result = self.analyzer.compute_atterberg_limits(
            liquid_limit=38.2,
            plastic_limit=21.5
        )

        assert result.plasticity_index == pytest.approx(16.7, abs=0.1)
        assert result.activity is not None

    def test_analyze_grain_size(self):
        """测试颗粒分析"""
        sizes = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
        percentages = np.array([5, 10, 15, 25, 35, 50, 65, 80, 90, 95, 100])

        result = self.analyzer.analyze_grain_size(sizes, percentages)

        assert result.d10 is not None
        assert result.d30 is not None
        assert result.d60 is not None
        assert result.cu is not None  # 不均匀系数
        assert result.cc is not None  # 曲率系数


class TestMechanicalProperties:
    """力学性质分析测试"""

    def setup_method(self):
        """测试前初始化"""
        self.analyzer = MechanicalProperties()

    def test_fit_mohr_coulomb(self):
        """测试莫尔-库仑参数拟合"""
        # 模拟直剪试验数据
        normal_stresses = np.array([50.0, 100.0, 150.0, 200.0])
        shear_stresses = np.array([35.0, 55.0, 75.0, 95.0])

        result = self.analyzer.fit_mohr_coulomb(normal_stresses, shear_stresses)

        assert result.cohesion > 0
        assert 0 < result.friction_angle < 45
        assert result.r_squared > 0.9

    def test_analyze_consolidation(self):
        """测试固结分析"""
        # 模拟固结试验数据
        pressures = np.array([12.5, 25, 50, 100, 200, 400])  # kPa
        void_ratios = np.array([1.2, 1.15, 1.08, 0.98, 0.85, 0.70])

        result = self.analyzer.analyze_consolidation(pressures, void_ratios)

        assert result.compression_index > 0  # Cc
        assert result.recompression_index is not None  # Cr
        assert result.preconsolidation_pressure is not None  # Pc

    def test_compute_bearing_capacity(self):
        """测试地基承载力计算"""
        result = self.analyzer.compute_bearing_capacity(
            cohesion=25.0,
            friction_angle=20.0,
            foundation_width=2.0,
            depth=1.0,
            unit_weight=18.0
        )

        assert result.ultimate > 0
        assert result.allowable > 0
        assert result.allowable < result.ultimate


class TestCompactionAnalysis:
    """压实分析测试"""

    def setup_method(self):
        """测试前初始化"""
        self.analyzer = CompactionAnalysis()

    def test_fit_compaction_curve(self):
        """测试压实曲线拟合"""
        # 模拟击实试验数据
        moisture_contents = np.array([8, 10, 12, 14, 16, 18, 20])
        dry_densities = np.array([1.65, 1.72, 1.78, 1.82, 1.80, 1.75, 1.68])

        result = self.analyzer.fit_compaction_curve(moisture_contents, dry_densities)

        assert result.optimum_moisture > 0
        assert result.max_dry_density > 0
        assert result.r_squared > 0.8

    def test_compute_compaction_degree(self):
        """测试压实度计算"""
        max_dry_density = 1.82
        field_dry_density = 1.75

        degree = self.analyzer.compute_compaction_degree(
            field_dry_density, max_dry_density
        )

        expected = field_dry_density / max_dry_density * 100
        assert degree == pytest.approx(expected, abs=0.1)

    def test_evaluate_quality(self):
        """测试压实质量评价"""
        result = self.analyzer.evaluate_quality(
            compaction_degree=96.5,
            requirement=95.0
        )

        assert result["qualified"]
        assert result["margin"] > 0


class TestSoilClassifier:
    """土体分类测试"""

    def setup_method(self):
        """测试前初始化"""
        self.classifier = SoilClassifier()

    def test_classify_uscs_fine_grained(self):
        """测试USCS细粒土分类"""
        # 高液限黏土
        classification = self.classifier.classify_uscs(
            liquid_limit=55.0,
            plasticity_index=30.0,
            fines_content=85.0
        )

        assert classification in ["CH", "MH"]

    def test_classify_uscs_coarse_grained(self):
        """测试USCS粗粒土分类"""
        # 级配良好砂
        classification = self.classifier.classify_uscs(
            liquid_limit=None,
            plasticity_index=None,
            fines_content=3.0,
            cu=8.0,
            cc=2.0,
            gravel_content=10.0,
            sand_content=87.0
        )

        assert classification in ["SW", "SP", "SW-SM"]

    def test_classify_aashto(self):
        """测试AASHTO分类"""
        classification = self.classifier.classify_aashto(
            liquid_limit=38.0,
            plasticity_index=16.0,
            passing_200=70.0
        )

        assert classification.startswith("A-")

    def test_classify_all(self):
        """测试综合分类"""
        result = self.classifier.classify_all(
            liquid_limit=38.0,
            plasticity_index=16.0,
            fines_content=70.0
        )

        assert "uscs" in result
        assert "aashto" in result


class TestSoilAnalyzer:
    """综合分析器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.analyzer = SoilAnalyzer()

    def test_comprehensive_analysis(self, sample_soil_data):
        """测试综合分析"""
        sample = SoilSample(
            sample_id=sample_soil_data["sample_id"],
            natural_moisture=sample_soil_data["natural_moisture"],
            liquid_limit=sample_soil_data["liquid_limit"],
            plastic_limit=sample_soil_data["plastic_limit"],
            specific_gravity=sample_soil_data["specific_gravity"],
            dry_density=sample_soil_data["dry_density"],
        )

        result = self.analyzer.comprehensive_analysis(sample)

        assert result is not None
        assert "physical_properties" in result or hasattr(result, "physical_properties")

    def test_estimate_parameters(self):
        """测试参数估算"""
        params = self.analyzer.estimate_parameters(
            soil_type="clay",
            known_params={"liquid_limit": 40.0, "plasticity_index": 18.0}
        )

        assert params is not None
        # 应该能估算出一些未知参数
