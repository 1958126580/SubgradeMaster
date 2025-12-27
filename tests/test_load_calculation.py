"""
荷载计算模块测试
================

测试应力计算和荷载组合功能。
"""

import pytest
import numpy as np

from subgrade_master.modules.load_calculation import (
    LoadCalculator,
    StressCalculator,
    LoadCombiner,
    PointLoad,
    DistributedLoad,
    VehicleLoad,
    LoadType,
    LoadCase,
)


class TestStressCalculator:
    """应力计算器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.calculator = StressCalculator()

    def test_boussinesq_point_load(self):
        """测试Boussinesq点荷载应力"""
        # 100 kN点荷载，在深度2m正下方的应力
        sigma_z = self.calculator.boussinesq_point_load(
            force=100.0,
            x=0,
            y=0,
            z=2.0
        )

        # 验证应力为正值
        assert sigma_z > 0

        # Boussinesq公式: σz = 3P/(2πz²) 在正下方
        expected = 3 * 100 / (2 * np.pi * 4)  # z² = 4
        assert sigma_z == pytest.approx(expected, rel=0.01)

    def test_boussinesq_stress_decreases_with_depth(self):
        """测试应力随深度衰减"""
        depths = [1, 2, 3, 4, 5]
        stresses = [
            self.calculator.boussinesq_point_load(100, 0, 0, z)
            for z in depths
        ]

        # 验证应力随深度递减
        for i in range(len(stresses) - 1):
            assert stresses[i] > stresses[i + 1]

    def test_boussinesq_stress_decreases_with_distance(self):
        """测试应力随水平距离衰减"""
        distances = [0, 1, 2, 3, 4]
        stresses = [
            self.calculator.boussinesq_point_load(100, r, 0, 2)
            for r in distances
        ]

        # 验证应力随距离递减
        for i in range(len(stresses) - 1):
            assert stresses[i] > stresses[i + 1]

    def test_rectangular_uniform_load(self, sample_load_data):
        """测试矩形均布荷载应力"""
        uniform = sample_load_data["uniform_load"]

        result = self.calculator.rectangular_uniform_load(
            q=uniform["q"],
            width=uniform["width"],
            length=uniform["length"],
            x=0,
            y=0,
            z=3.0
        )

        assert "sigma_z" in result
        assert result["sigma_z"] > 0

    def test_circular_uniform_load(self):
        """测试圆形均布荷载应力"""
        # 20 kPa均布荷载，半径2m，深度3m处中心点应力
        sigma_z = self.calculator.circular_uniform_load(
            q=20.0,
            radius=2.0,
            r=0,
            z=3.0
        )

        assert sigma_z > 0
        # 应该小于表面荷载
        assert sigma_z < 20.0

    def test_strip_load(self):
        """测试条形荷载应力"""
        # 条形荷载宽度2m，强度30kPa
        sigma_z = self.calculator.strip_load(
            q=30.0,
            width=2.0,
            x=0,
            z=2.0
        )

        assert sigma_z > 0

    def test_compute_stress_field(self):
        """测试应力场计算"""
        x = np.linspace(-5, 5, 11)
        z = np.linspace(0.5, 5, 10)

        field = self.calculator.compute_stress_field(
            force=100.0,
            x_range=x,
            z_range=z
        )

        assert field.shape == (len(z), len(x))
        # 最大应力应该在浅层中心
        max_idx = np.unravel_index(np.argmax(field), field.shape)
        assert max_idx[0] == 0  # 最浅处

    def test_compute_influence_depth(self):
        """测试影响深度计算"""
        depth = self.calculator.compute_influence_depth(
            force=100.0,
            threshold=1.0  # 1 kPa阈值
        )

        assert depth > 0
        # 验证在该深度处应力确实小于阈值
        sigma = self.calculator.boussinesq_point_load(100, 0, 0, depth)
        assert sigma <= 1.0


class TestLoadCombiner:
    """荷载组合器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.combiner = LoadCombiner()

    def test_ultimate_combination(self):
        """测试极限组合"""
        dead_load = 100.0  # 恒载
        live_load = 50.0  # 活载

        combined = self.combiner.ultimate_combination(
            dead_load=dead_load,
            live_load=live_load
        )

        # 极限组合应该大于各单项荷载
        assert combined > dead_load
        assert combined > live_load

    def test_serviceability_combination(self):
        """测试正常使用组合"""
        dead_load = 100.0
        live_load = 50.0

        combined = self.combiner.serviceability_combination(
            dead_load=dead_load,
            live_load=live_load
        )

        # 正常使用组合通常接近荷载之和
        assert combined <= dead_load + live_load

    def test_find_critical_combination(self):
        """测试关键组合查找"""
        cases = [
            LoadCase(name="Case1", dead=100, live=30),
            LoadCase(name="Case2", dead=100, live=50),
            LoadCase(name="Case3", dead=100, live=40),
        ]

        critical = self.combiner.find_critical_combination(cases)

        assert critical.name == "Case2"  # 活载最大的组合


class TestLoadModels:
    """荷载模型测试"""

    def test_point_load(self):
        """测试点荷载模型"""
        load = PointLoad(
            name="P1",
            x=1.0,
            y=2.0,
            z=0.0,
            force=100.0
        )

        assert load.force == 100.0
        assert load.load_type == LoadType.DEAD

    def test_distributed_load(self):
        """测试分布荷载模型"""
        load = DistributedLoad(
            name="Q1",
            x=0.0,
            y=0.0,
            width=3.0,
            length=6.0,
            intensity=20.0
        )

        assert load.intensity == 20.0
        # 总力 = 强度 × 面积
        assert load.total_force == pytest.approx(20 * 3 * 6, rel=0.01)

    def test_vehicle_load_highway_class_i(self):
        """测试公路I级车辆荷载"""
        load = VehicleLoad.highway_class_i()

        assert load is not None
        assert load.axle_loads is not None
        assert len(load.axle_loads) > 0


class TestLoadCalculator:
    """荷载计算器综合测试"""

    def setup_method(self):
        """测试前初始化"""
        self.calculator = LoadCalculator()

    def test_compute_stress_at_point(self, sample_load_data):
        """测试指定点应力计算"""
        # 添加点荷载
        for pl in sample_load_data["point_loads"]:
            load = PointLoad(
                name=f"P{pl['x']}",
                x=pl["x"],
                y=pl["y"],
                force=pl["force"]
            )
            self.calculator.add_load(load)

        # 计算点(1, 0, 2)处的应力
        sigma = self.calculator.compute_stress_at_point(1, 0, 2)

        assert sigma > 0

    def test_compute_stress_at_depth(self, sample_load_data):
        """测试指定深度应力分布"""
        # 添加均布荷载
        uniform = sample_load_data["uniform_load"]
        load = DistributedLoad(
            name="Q1",
            x=0,
            y=0,
            width=uniform["width"],
            length=uniform["length"],
            intensity=uniform["q"]
        )
        self.calculator.add_load(load)

        # 计算深度3m处的应力分布
        x = np.linspace(-5, 5, 21)
        y = np.zeros_like(x)

        stresses = self.calculator.compute_stress_at_depth(x, y, z=3.0)

        assert len(stresses) == len(x)
        # 中心处应力最大
        max_idx = np.argmax(stresses)
        assert abs(x[max_idx]) < 1.0  # 接近中心

    def test_compute_stress_profile(self, sample_load_data):
        """测试应力随深度变化曲线"""
        for pl in sample_load_data["point_loads"]:
            load = PointLoad(
                name=f"P{pl['x']}",
                x=pl["x"],
                y=pl["y"],
                force=pl["force"]
            )
            self.calculator.add_load(load)

        # 计算中心点应力剖面
        depths = np.linspace(0.5, 10, 20)
        stresses = self.calculator.compute_stress_profile(1, 0, depths)

        assert len(stresses) == len(depths)
        # 应力应该随深度递减
        assert stresses[0] > stresses[-1]

    def test_superposition(self, sample_load_data):
        """测试荷载叠加"""
        # 单独计算每个点荷载的应力
        calc = StressCalculator()

        individual_stresses = []
        for pl in sample_load_data["point_loads"]:
            sigma = calc.boussinesq_point_load(
                force=pl["force"],
                x=1 - pl["x"],  # 相对于计算点
                y=0 - pl["y"],
                z=2
            )
            individual_stresses.append(sigma)

        # 叠加应该等于各荷载效应之和
        total = sum(individual_stresses)

        # 使用LoadCalculator计算
        for pl in sample_load_data["point_loads"]:
            load = PointLoad(
                name=f"P{pl['x']}",
                x=pl["x"],
                y=pl["y"],
                force=pl["force"]
            )
            self.calculator.add_load(load)

        combined = self.calculator.compute_stress_at_point(1, 0, 2)

        assert combined == pytest.approx(total, rel=0.01)
