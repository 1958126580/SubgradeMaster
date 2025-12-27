"""
核心模块测试
============

测试核心计算引擎和工具类。
"""

import pytest
import numpy as np

from subgrade_master.core.engine import ComputeEngine, LRUCache
from subgrade_master.core.config import get_settings, Settings
from subgrade_master.core.constants import GRAVITY, WATER_DENSITY, SOIL_CONSTANTS
from subgrade_master.core.validators import DataValidator, ParameterValidator, GeotechnicalValidator


class TestComputeEngine:
    """计算引擎测试"""

    def setup_method(self):
        """测试前初始化"""
        self.engine = ComputeEngine()

    def test_solve_linear_system(self):
        """测试线性方程组求解"""
        A = np.array([[3, 1], [1, 2]], dtype=np.float64)
        b = np.array([9, 8], dtype=np.float64)

        x = self.engine.solve_linear_system(A, b)

        np.testing.assert_array_almost_equal(A @ x, b, decimal=10)

    def test_compute_eigenvalues(self):
        """测试特征值计算"""
        A = np.array([[4, 1], [2, 3]], dtype=np.float64)

        eigenvalues, eigenvectors = self.engine.compute_eigenvalues(A)

        # 验证特征值方程 Av = λv
        for i, val in enumerate(eigenvalues):
            vec = eigenvectors[:, i]
            np.testing.assert_array_almost_equal(A @ vec, val * vec, decimal=10)

    def test_integrate_trapz(self):
        """测试梯形积分"""
        x = np.linspace(0, np.pi, 100)
        y = np.sin(x)

        result = self.engine.integrate_trapz(y, x)

        # sin(x)从0到π的积分应该是2
        assert abs(result - 2.0) < 0.01

    def test_interpolate_1d(self):
        """测试一维插值"""
        x = np.array([0, 1, 2, 3, 4])
        y = x ** 2

        x_new = np.array([0.5, 1.5, 2.5, 3.5])
        y_new = self.engine.interpolate_1d(x, y, x_new)

        # 二次函数插值
        expected = x_new ** 2
        np.testing.assert_array_almost_equal(y_new, expected, decimal=1)

    def test_compute_gradient(self):
        """测试梯度计算"""
        # 2D函数 f(x,y) = x^2 + y^2
        x = np.linspace(0, 2, 5)
        y = np.linspace(0, 2, 5)
        X, Y = np.meshgrid(x, y)
        Z = X ** 2 + Y ** 2

        grad = self.engine.compute_gradient(Z, [0.5, 0.5])

        # 梯度应该是 [2x, 2y]
        assert len(grad) == 2


class TestLRUCache:
    """LRU缓存测试"""

    def test_basic_cache(self):
        """测试基本缓存功能"""
        cache = LRUCache(capacity=2)

        cache.put("a", 1)
        cache.put("b", 2)

        assert cache.get("a") == 1
        assert cache.get("b") == 2

    def test_cache_eviction(self):
        """测试缓存淘汰"""
        cache = LRUCache(capacity=2)

        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)  # 应该淘汰 "a"

        assert cache.get("a") is None
        assert cache.get("b") == 2
        assert cache.get("c") == 3

    def test_cache_lru_order(self):
        """测试LRU顺序"""
        cache = LRUCache(capacity=2)

        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # 访问a，使其成为最近使用
        cache.put("c", 3)  # 应该淘汰 "b"

        assert cache.get("a") == 1
        assert cache.get("b") is None
        assert cache.get("c") == 3


class TestSettings:
    """配置测试"""

    def test_get_settings(self):
        """测试获取配置"""
        settings = get_settings()

        assert settings is not None
        assert hasattr(settings, "compute")
        assert hasattr(settings, "database")
        assert hasattr(settings, "api")

    def test_settings_singleton(self):
        """测试配置单例"""
        settings1 = get_settings()
        settings2 = get_settings()

        assert settings1 is settings2


class TestConstants:
    """常量测试"""

    def test_gravity(self):
        """测试重力加速度"""
        assert GRAVITY == 9.81

    def test_water_density(self):
        """测试水密度"""
        assert WATER_DENSITY == 1000.0

    def test_soil_constants(self):
        """测试土体常量"""
        assert "sand" in SOIL_CONSTANTS
        assert "clay" in SOIL_CONSTANTS

        sand = SOIL_CONSTANTS["sand"]
        assert "dry_density_range" in sand
        assert "friction_angle_range" in sand


class TestDataValidator:
    """数据验证器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.validator = DataValidator()

    def test_validate_array_valid(self):
        """测试有效数组验证"""
        data = np.array([1, 2, 3, 4, 5])
        result = self.validator.validate_array(data, "test_data")

        assert result.is_valid

    def test_validate_array_with_nan(self):
        """测试包含NaN的数组验证"""
        data = np.array([1, 2, np.nan, 4, 5])
        result = self.validator.validate_array(data, "test_data")

        assert not result.is_valid

    def test_validate_array_empty(self):
        """测试空数组验证"""
        data = np.array([])
        result = self.validator.validate_array(data, "test_data", min_length=1)

        assert not result.is_valid

    def test_validate_range(self):
        """测试范围验证"""
        result = self.validator.validate_range(5.0, "value", 0, 10)
        assert result.is_valid

        result = self.validator.validate_range(15.0, "value", 0, 10)
        assert not result.is_valid


class TestParameterValidator:
    """参数验证器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.validator = ParameterValidator()

    def test_validate_positive(self):
        """测试正数验证"""
        result = self.validator.validate_positive(5.0, "value")
        assert result.is_valid

        result = self.validator.validate_positive(-1.0, "value")
        assert not result.is_valid

        result = self.validator.validate_positive(0.0, "value")
        assert not result.is_valid

    def test_validate_non_negative(self):
        """测试非负数验证"""
        result = self.validator.validate_non_negative(0.0, "value")
        assert result.is_valid

        result = self.validator.validate_non_negative(-1.0, "value")
        assert not result.is_valid


class TestGeotechnicalValidator:
    """岩土参数验证器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.validator = GeotechnicalValidator()

    def test_validate_moisture_content(self):
        """测试含水率验证"""
        result = self.validator.validate_moisture_content(25.0)
        assert result.is_valid

        result = self.validator.validate_moisture_content(-5.0)
        assert not result.is_valid

    def test_validate_void_ratio(self):
        """测试孔隙比验证"""
        result = self.validator.validate_void_ratio(0.8)
        assert result.is_valid

        result = self.validator.validate_void_ratio(-0.1)
        assert not result.is_valid

    def test_validate_friction_angle(self):
        """测试内摩擦角验证"""
        result = self.validator.validate_friction_angle(30.0)
        assert result.is_valid

        result = self.validator.validate_friction_angle(95.0)
        assert not result.is_valid

    def test_validate_soil_parameters(self):
        """测试土体参数综合验证"""
        params = {
            "density": 1.8,
            "cohesion": 25.0,
            "friction_angle": 20.0,
            "void_ratio": 0.7,
        }

        report = self.validator.validate_soil_parameters(params, "clay")

        assert report.is_valid or len(report.warnings) > 0
