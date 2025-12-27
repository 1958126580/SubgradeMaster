"""
沉降预测模块测试
================

测试沉降计算和预测功能。
"""

import pytest
import numpy as np

from subgrade_master.modules.settlement_prediction import (
    SettlementPredictor,
    ConsolidationAnalyzer,
    SoilLayer,
    GroundProfile,
)


class TestConsolidationAnalyzer:
    """固结分析器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.analyzer = ConsolidationAnalyzer()

    def test_compute_degree_terzaghi(self):
        """测试太沙基固结度计算"""
        # Tv = 0.197 时 U ≈ 50%
        U = self.analyzer.compute_degree_terzaghi(Tv=0.197)
        assert U == pytest.approx(0.5, abs=0.05)

        # Tv = 0.848 时 U ≈ 90%
        U = self.analyzer.compute_degree_terzaghi(Tv=0.848)
        assert U == pytest.approx(0.9, abs=0.05)

        # Tv = 0 时 U = 0
        U = self.analyzer.compute_degree_terzaghi(Tv=0)
        assert U == pytest.approx(0, abs=0.01)

    def test_compute_time_settlement(self):
        """测试时间-沉降计算"""
        times = np.array([0, 30, 60, 90, 180, 365])  # 天
        cv = 1e-7  # m²/s
        H = 5.0  # 排水路径长度

        settlements = self.analyzer.compute_time_settlement(
            times=times,
            cv=cv,
            H=H,
            S_final=0.1  # 最终沉降100mm
        )

        assert len(settlements) == len(times)
        assert settlements[0] == 0  # 初始沉降为0
        assert settlements[-1] < 0.1  # 最终沉降趋近但未达到
        # 沉降应该单调递增
        assert all(np.diff(settlements) >= 0)

    def test_compute_pore_pressure(self):
        """测试孔隙水压力分布"""
        depths = np.linspace(0, 10, 11)
        u = self.analyzer.compute_pore_pressure_distribution(
            depths=depths,
            initial_pressure=100.0,  # kPa
            Tv=0.5
        )

        assert len(u) == len(depths)
        # 表面和底部排水，孔压应该为0
        assert u[0] == pytest.approx(0, abs=1)
        assert u[-1] == pytest.approx(0, abs=1)
        # 中间孔压最大
        assert max(u) == u[len(u) // 2] or max(u) == u[len(u) // 2 + 1]


class TestSettlementPredictor:
    """沉降预测器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.predictor = SettlementPredictor()

    def test_compute_immediate_settlement(self):
        """测试瞬时沉降计算"""
        settlement = self.predictor.compute_immediate_settlement(
            pressure=100.0,  # kPa
            width=3.0,  # m
            E=30000.0,  # kPa
            nu=0.3
        )

        assert settlement > 0
        # 验证合理性：对于弹性材料，沉降应该是压力和尺寸的函数
        # s ≈ q * B * (1 - ν²) / E * 影响系数

    def test_compute_consolidation_settlement(self):
        """测试固结沉降计算"""
        layers = [
            SoilLayer(
                name="Layer1",
                thickness=2.0,
                e0=0.8,
                Cc=0.3,
                Cr=0.05,
                sigma_p=100.0,
                sigma_0=50.0
            ),
            SoilLayer(
                name="Layer2",
                thickness=3.0,
                e0=0.7,
                Cc=0.25,
                Cr=0.04,
                sigma_p=150.0,
                sigma_0=80.0
            ),
        ]

        settlement = self.predictor.compute_consolidation_settlement_layersum(
            layers=layers,
            delta_sigma=50.0  # 附加应力50kPa
        )

        assert settlement > 0

    def test_predict_hyperbolic(self, sample_settlement_data):
        """测试双曲线预测"""
        times = np.array(sample_settlement_data["times"])
        settlements = np.array(sample_settlement_data["settlements"])

        result = self.predictor.predict_hyperbolic(times, settlements)

        assert result.predicted_final > settlements[-1]
        assert result.r_squared > 0.8
        assert result.days_to_stable > 0

    def test_predict_exponential(self, sample_settlement_data):
        """测试指数预测"""
        times = np.array(sample_settlement_data["times"])
        settlements = np.array(sample_settlement_data["settlements"])

        result = self.predictor.predict_exponential(times, settlements)

        assert result.predicted_final > settlements[-1]
        assert result.r_squared > 0.5

    def test_predict_asaoka(self, sample_settlement_data):
        """测试浅冈法预测"""
        times = np.array(sample_settlement_data["times"])
        settlements = np.array(sample_settlement_data["settlements"])

        result = self.predictor.predict_asaoka(times, settlements)

        assert result.predicted_final > settlements[-1]

    def test_compare_methods(self, sample_settlement_data):
        """测试比较不同预测方法"""
        times = np.array(sample_settlement_data["times"])
        settlements = np.array(sample_settlement_data["settlements"])

        results = {}
        for method in ["hyperbolic", "exponential", "asaoka"]:
            if method == "hyperbolic":
                results[method] = self.predictor.predict_hyperbolic(times, settlements)
            elif method == "exponential":
                results[method] = self.predictor.predict_exponential(times, settlements)
            else:
                results[method] = self.predictor.predict_asaoka(times, settlements)

        # 所有方法的预测最终值应该在合理范围内
        finals = [r.predicted_final for r in results.values()]
        assert max(finals) / min(finals) < 3  # 差异不超过3倍


class TestSoilLayer:
    """土层模型测试"""

    def test_create_layer(self):
        """测试创建土层"""
        layer = SoilLayer(
            name="黏土层",
            thickness=5.0,
            e0=0.8,
            Cc=0.3,
            sigma_0=50.0
        )

        assert layer.thickness == 5.0
        assert layer.e0 == 0.8

    def test_compression_settlement(self):
        """测试压缩沉降计算"""
        layer = SoilLayer(
            name="正常固结黏土",
            thickness=5.0,
            e0=0.8,
            Cc=0.3,
            sigma_p=100.0,
            sigma_0=100.0
        )

        # 计算附加应力50kPa引起的沉降
        delta_sigma = 50.0
        settlement = layer.compute_settlement(delta_sigma)

        # s = H * Cc * log((σ0 + Δσ) / σ0) / (1 + e0)
        expected = 5.0 * 0.3 * np.log10(150 / 100) / (1 + 0.8)
        assert settlement == pytest.approx(expected, rel=0.1)


class TestGroundProfile:
    """地层剖面测试"""

    def test_create_profile(self):
        """测试创建地层剖面"""
        layers = [
            SoilLayer("填土", thickness=1.0, e0=0.9),
            SoilLayer("黏土", thickness=3.0, e0=0.8),
            SoilLayer("砂土", thickness=5.0, e0=0.6),
        ]

        profile = GroundProfile(layers=layers, water_table=1.5)

        assert profile.total_thickness == 9.0
        assert profile.water_table == 1.5
        assert len(profile.layers) == 3

    def test_get_layer_at_depth(self):
        """测试获取指定深度土层"""
        layers = [
            SoilLayer("填土", thickness=1.0, e0=0.9),
            SoilLayer("黏土", thickness=3.0, e0=0.8),
            SoilLayer("砂土", thickness=5.0, e0=0.6),
        ]

        profile = GroundProfile(layers=layers)

        layer = profile.get_layer_at_depth(0.5)
        assert layer.name == "填土"

        layer = profile.get_layer_at_depth(2.0)
        assert layer.name == "黏土"

        layer = profile.get_layer_at_depth(6.0)
        assert layer.name == "砂土"

    def test_compute_overburden(self):
        """测试自重应力计算"""
        layers = [
            SoilLayer("填土", thickness=1.0, e0=0.9, unit_weight=18.0),
            SoilLayer("黏土", thickness=3.0, e0=0.8, unit_weight=19.0),
        ]

        profile = GroundProfile(layers=layers, water_table=1.0)

        # 深度0.5m处（水面以上）
        sigma = profile.compute_overburden(0.5)
        assert sigma == pytest.approx(18.0 * 0.5, rel=0.01)

        # 深度2.0m处（水面以下）
        sigma = profile.compute_overburden(2.0)
        # 需要考虑浮力
