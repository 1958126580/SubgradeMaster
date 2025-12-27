"""
应力计算模块
============

本模块提供地基附加应力计算功能，基于弹性力学理论。

计算方法:
    1. Boussinesq解（集中力）
    2. Flamant解（线荷载）
    3. 矩形均布荷载
    4. 圆形均布荷载
    5. 三角形分布荷载
    6. 任意形状荷载（数值积分）

参考理论:
    - Boussinesq (1885) 弹性半空间理论
    - Westergaard (1938) 层状介质理论
    - Mindlin (1936) 内部点荷载理论

使用示例:
    >>> from subgrade_master.modules.load_calculation import StressCalculator
    >>> calc = StressCalculator()
    >>> stress = calc.boussinesq_point_load(P=100, r=1.0, z=2.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union
import numpy as np
from scipy import integrate
from loguru import logger

from subgrade_master.core.engine import ComputeEngine, get_compute_engine
from subgrade_master.core.gpu_accelerator import GPUAccelerator, get_gpu_accelerator
from subgrade_master.modules.load_calculation.models import (
    PointLoad,
    DistributedLoad,
    VehicleLoad,
    Position,
    StressResult,
)


@dataclass
class InfluenceCoefficient:
    """
    应力影响系数

    属性:
        K_sigma_z: 竖向应力影响系数
        K_sigma_x: 水平X向应力影响系数
        K_sigma_y: 水平Y向应力影响系数
        K_tau_xz: XZ剪应力影响系数
    """
    K_sigma_z: float
    K_sigma_x: float = 0.0
    K_sigma_y: float = 0.0
    K_tau_xz: float = 0.0


class StressCalculator:
    """
    应力计算器

    提供多种理论模型的应力计算功能，支持GPU加速。

    属性:
        engine: 计算引擎
        gpu: GPU加速器
        poisson_ratio: 泊松比（用于Westergaard解）

    方法:
        boussinesq_point_load: Boussinesq点荷载解
        boussinesq_line_load: 线荷载解
        rectangular_load: 矩形均布荷载
        circular_load: 圆形均布荷载
        compute_stress_field: 计算应力场

    使用示例:
        >>> calc = StressCalculator()
        >>> result = calc.boussinesq_point_load(P=100, r=1.0, z=2.0)
        >>> print(f"竖向应力: {result.sigma_z:.2f} kPa")
    """

    def __init__(
        self,
        engine: Optional[ComputeEngine] = None,
        poisson_ratio: float = 0.3
    ):
        """
        初始化应力计算器

        参数:
            engine: 计算引擎实例
            poisson_ratio: 泊松比（默认0.3）
        """
        self.engine = engine or get_compute_engine()
        self.gpu = get_gpu_accelerator()
        self.poisson_ratio = poisson_ratio

        logger.debug("应力计算器已初始化")

    def boussinesq_point_load(
        self,
        P: float,
        r: float,
        z: float,
        x: float = 0.0,
        y: float = 0.0
    ) -> StressResult:
        """
        Boussinesq集中力解

        计算弹性半空间表面作用集中力引起的应力。

        参数:
            P: 集中力 (kN)
            r: 水平距离 (m)，r = sqrt(x² + y²)
            z: 深度 (m)
            x: X坐标 (m)
            y: Y坐标 (m)

        返回:
            StressResult: 应力计算结果

        公式:
            σz = (3P / 2πz²) * cos⁵θ
            其中 cosθ = z / R, R = sqrt(r² + z²)
        """
        if z <= 0:
            return StressResult(
                position=Position(x, y, z),
                depth=z
            )

        # 如果r未提供但有x,y坐标
        if r == 0 and (x != 0 or y != 0):
            r = np.sqrt(x**2 + y**2)

        R = np.sqrt(r**2 + z**2)
        cos_theta = z / R

        # 竖向应力
        sigma_z = (3 * P / (2 * np.pi * z**2)) * cos_theta**5

        # 径向应力（水平）
        sin_theta = r / R if R > 0 else 0

        # 简化的水平应力计算（假设轴对称）
        nu = self.poisson_ratio
        sigma_r = (P / (2 * np.pi)) * (
            (3 * r**2 * z) / R**5 - (1 - 2*nu) / (R * (R + z))
        )

        # 剪应力
        tau_rz = (3 * P * r * z**2) / (2 * np.pi * R**5)

        # 转换为直角坐标系
        if r > 0:
            cos_alpha = x / r
            sin_alpha = y / r
        else:
            cos_alpha = 1
            sin_alpha = 0

        sigma_x = sigma_r * cos_alpha**2
        sigma_y = sigma_r * sin_alpha**2
        tau_xz = tau_rz * cos_alpha
        tau_yz = tau_rz * sin_alpha

        # 主应力
        sigma_1 = max(sigma_z, sigma_r)
        sigma_3 = min(sigma_z, sigma_r)

        return StressResult(
            position=Position(x, y, z),
            sigma_z=sigma_z,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            tau_xz=tau_xz,
            tau_yz=tau_yz,
            sigma_1=sigma_1,
            sigma_3=sigma_3,
            depth=z
        )

    def boussinesq_line_load(
        self,
        q: float,
        x: float,
        z: float
    ) -> StressResult:
        """
        Flamant线荷载解（平面应变）

        参数:
            q: 线荷载强度 (kN/m)
            x: 水平距离 (m)
            z: 深度 (m)

        返回:
            StressResult: 应力计算结果
        """
        if z <= 0:
            return StressResult(position=Position(x, 0, z), depth=z)

        R2 = x**2 + z**2

        # 应力分量
        sigma_z = (2 * q * z**3) / (np.pi * R2**2)
        sigma_x = (2 * q * x**2 * z) / (np.pi * R2**2)
        tau_xz = (2 * q * x * z**2) / (np.pi * R2**2)

        # 平面应变情况下的y向应力
        nu = self.poisson_ratio
        sigma_y = nu * (sigma_x + sigma_z)

        # 主应力
        sigma_avg = (sigma_x + sigma_z) / 2
        tau_max = np.sqrt(((sigma_x - sigma_z) / 2)**2 + tau_xz**2)
        sigma_1 = sigma_avg + tau_max
        sigma_3 = sigma_avg - tau_max

        return StressResult(
            position=Position(x, 0, z),
            sigma_z=sigma_z,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            tau_xz=tau_xz,
            sigma_1=sigma_1,
            sigma_3=sigma_3,
            depth=z
        )

    def rectangular_uniform_load(
        self,
        q: float,
        a: float,
        b: float,
        x: float,
        y: float,
        z: float
    ) -> StressResult:
        """
        矩形均布荷载应力计算

        使用角点法计算矩形均布荷载下任意点的应力。

        参数:
            q: 荷载强度 (kPa)
            a: 矩形长度的一半 (m)，沿X方向
            b: 矩形宽度的一半 (m)，沿Y方向
            x: 计算点X坐标 (m)，相对于矩形中心
            y: 计算点Y坐标 (m)，相对于矩形中心
            z: 深度 (m)

        返回:
            StressResult: 应力计算结果
        """
        if z <= 0:
            return StressResult(position=Position(x, y, z), depth=z)

        # 将计算点分解为4个角点矩形的叠加
        # 计算4个子矩形的应力贡献
        corners = [
            (a - x, b - y),   # 右上
            (a - x, b + y),   # 右下
            (a + x, b - y),   # 左上
            (a + x, b + y),   # 左下
        ]

        sigma_z_total = 0.0

        for ax, by in corners:
            if ax > 0 and by > 0:
                # 角点法应力系数
                K = self._corner_stress_coefficient(ax, by, z)
                sigma_z_total += q * K

        # 简化：只计算竖向应力
        # 水平应力需要更复杂的积分
        sigma_x = 0.3 * sigma_z_total  # 简化估算
        sigma_y = 0.3 * sigma_z_total

        return StressResult(
            position=Position(x, y, z),
            sigma_z=sigma_z_total,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            sigma_1=sigma_z_total,
            sigma_3=min(sigma_x, sigma_y),
            depth=z
        )

    def _corner_stress_coefficient(self, a: float, b: float, z: float) -> float:
        """
        计算角点应力系数

        参数:
            a: 矩形长度 (m)
            b: 矩形宽度 (m)
            z: 深度 (m)

        返回:
            应力系数 K
        """
        m = a / z
        n = b / z

        R = np.sqrt(m**2 + n**2 + 1)

        term1 = (m * n * R) / (R**2 + m**2 * n**2) * (m**2 + n**2 + 2) / (R**2)
        term2 = np.arctan(m * n / (R))

        K = (1 / (4 * np.pi)) * (term1 + term2)

        return K

    def circular_uniform_load(
        self,
        q: float,
        R: float,
        r: float,
        z: float
    ) -> StressResult:
        """
        圆形均布荷载应力计算

        参数:
            q: 荷载强度 (kPa)
            R: 圆形半径 (m)
            r: 水平距离（到圆心）(m)
            z: 深度 (m)

        返回:
            StressResult: 应力计算结果
        """
        if z <= 0:
            return StressResult(position=Position(r, 0, z), depth=z)

        # 圆心下方点的解析解
        if r == 0:
            # σz = q * [1 - z³ / (R² + z²)^(3/2)]
            sigma_z = q * (1 - z**3 / (R**2 + z**2)**1.5)
        else:
            # 非圆心点需要数值积分
            sigma_z = self._circular_load_integral(q, R, r, z)

        # 简化的水平应力估算
        sigma_r = 0.3 * sigma_z

        return StressResult(
            position=Position(r, 0, z),
            sigma_z=sigma_z,
            sigma_x=sigma_r,
            sigma_y=sigma_r,
            sigma_1=sigma_z,
            sigma_3=sigma_r,
            depth=z
        )

    def _circular_load_integral(
        self,
        q: float,
        R: float,
        r: float,
        z: float
    ) -> float:
        """
        圆形荷载数值积分

        使用数值积分计算非圆心点处的应力。
        """
        def integrand(theta: float, rho: float) -> float:
            # 计算点到微元的距离
            x_diff = r - rho * np.cos(theta)
            y_diff = rho * np.sin(theta)
            dist = np.sqrt(x_diff**2 + y_diff**2)

            # Boussinesq解的核函数
            R_3d = np.sqrt(dist**2 + z**2)
            if R_3d > 0:
                return (3 * z**3 * rho) / (2 * np.pi * R_3d**5)
            return 0

        # 二重积分
        result, _ = integrate.dblquad(
            lambda rho, theta: integrand(theta, rho),
            0, 2 * np.pi,  # theta范围
            lambda _: 0,   # rho下限
            lambda _: R    # rho上限
        )

        return q * result

    def strip_load(
        self,
        q: float,
        B: float,
        x: float,
        z: float
    ) -> StressResult:
        """
        条形均布荷载应力计算（平面应变）

        参数:
            q: 荷载强度 (kPa)
            B: 条形宽度 (m)
            x: 水平距离（到条形中心）(m)
            z: 深度 (m)

        返回:
            StressResult: 应力计算结果
        """
        if z <= 0:
            return StressResult(position=Position(x, 0, z), depth=z)

        b = B / 2  # 半宽度

        # 使用角点法叠加
        # 角度参数
        alpha1 = np.arctan((x + b) / z)
        alpha2 = np.arctan((x - b) / z)
        alpha = alpha1 - alpha2

        beta1 = np.arctan((x + b) / z)
        beta2 = np.arctan((x - b) / z)

        # 应力分量
        sigma_z = (q / np.pi) * (alpha + np.sin(alpha) * np.cos(alpha + 2 * beta2))
        sigma_x = (q / np.pi) * (alpha - np.sin(alpha) * np.cos(alpha + 2 * beta2))
        tau_xz = (q / np.pi) * np.sin(alpha) * np.sin(alpha + 2 * beta2)

        # 主应力
        sigma_avg = (sigma_x + sigma_z) / 2
        tau_max = np.sqrt(((sigma_x - sigma_z) / 2)**2 + tau_xz**2)
        sigma_1 = sigma_avg + tau_max
        sigma_3 = sigma_avg - tau_max

        return StressResult(
            position=Position(x, 0, z),
            sigma_z=sigma_z,
            sigma_x=sigma_x,
            tau_xz=tau_xz,
            sigma_1=sigma_1,
            sigma_3=sigma_3,
            depth=z
        )

    def triangular_load(
        self,
        q_max: float,
        B: float,
        x: float,
        z: float
    ) -> StressResult:
        """
        三角形分布荷载应力计算

        荷载从0线性增加到q_max。

        参数:
            q_max: 最大荷载强度 (kPa)
            B: 分布宽度 (m)
            x: 水平距离 (m)
            z: 深度 (m)

        返回:
            StressResult: 应力计算结果
        """
        if z <= 0:
            return StressResult(position=Position(x, 0, z), depth=z)

        # 积分计算
        def integrand(xi: float) -> float:
            # 三角形分布：q(xi) = q_max * xi / B
            q_xi = q_max * xi / B

            # 距离
            R = np.sqrt((x - xi)**2 + z**2)
            if R > 0:
                return (2 * q_xi * z**3) / (np.pi * R**4)
            return 0

        # 数值积分
        sigma_z, _ = integrate.quad(integrand, 0, B)

        return StressResult(
            position=Position(x, 0, z),
            sigma_z=sigma_z,
            depth=z
        )

    def compute_stress_field(
        self,
        load: Union[PointLoad, DistributedLoad, VehicleLoad],
        x_range: Tuple[float, float],
        z_range: Tuple[float, float],
        nx: int = 50,
        nz: int = 50,
        y: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算应力场

        在指定区域内计算应力分布。

        参数:
            load: 荷载对象
            x_range: X坐标范围 (x_min, x_max)
            z_range: Z坐标范围 (z_min, z_max)
            nx: X方向网格数
            nz: Z方向网格数
            y: Y坐标（默认0）

        返回:
            (X网格, Z网格, 应力场)
        """
        x_arr = np.linspace(x_range[0], x_range[1], nx)
        z_arr = np.linspace(max(0.01, z_range[0]), z_range[1], nz)

        X, Z = np.meshgrid(x_arr, z_arr)
        sigma_z = np.zeros_like(X)

        # 根据荷载类型计算
        if isinstance(load, PointLoad):
            for i in range(nz):
                for j in range(nx):
                    r = np.sqrt((X[i, j] - load.x)**2 + (y - load.y)**2)
                    result = self.boussinesq_point_load(
                        P=load.magnitude,
                        r=r,
                        z=Z[i, j],
                        x=X[i, j],
                        y=y
                    )
                    sigma_z[i, j] = result.sigma_z

        elif isinstance(load, DistributedLoad):
            for i in range(nz):
                for j in range(nx):
                    if load.shape == "rectangular":
                        result = self.rectangular_uniform_load(
                            q=load.intensity,
                            a=load.length / 2,
                            b=load.width / 2,
                            x=X[i, j] - load.center_x,
                            y=y - load.center_y,
                            z=Z[i, j]
                        )
                    elif load.shape == "circular":
                        r = np.sqrt((X[i, j] - load.center_x)**2 +
                                   (y - load.center_y)**2)
                        result = self.circular_uniform_load(
                            q=load.intensity,
                            R=load.width / 2,
                            r=r,
                            z=Z[i, j]
                        )
                    else:  # strip
                        result = self.strip_load(
                            q=load.intensity,
                            B=load.width,
                            x=X[i, j] - load.center_x,
                            z=Z[i, j]
                        )
                    sigma_z[i, j] = result.sigma_z

        elif isinstance(load, VehicleLoad):
            # 车辆荷载作为多个轮荷载叠加
            wheel_positions = load.get_wheel_positions()
            for wx, wy, wl in wheel_positions:
                tire_pressure = load.get_tire_pressure()
                tire_load = DistributedLoad(
                    intensity=tire_pressure,
                    width=load.tire_width,
                    length=load.tire_length,
                    center_x=wx,
                    center_y=wy,
                    shape="rectangular"
                )
                for i in range(nz):
                    for j in range(nx):
                        result = self.rectangular_uniform_load(
                            q=tire_pressure,
                            a=load.tire_length / 2,
                            b=load.tire_width / 2,
                            x=X[i, j] - wx,
                            y=y - wy,
                            z=Z[i, j]
                        )
                        sigma_z[i, j] += result.sigma_z * load.impact_factor

        logger.debug(f"应力场计算完成: {nx}×{nz}网格")

        return X, Z, sigma_z

    def compute_influence_depth(
        self,
        load: DistributedLoad,
        threshold_ratio: float = 0.1
    ) -> float:
        """
        计算应力影响深度

        确定应力衰减到表面应力一定比例时的深度。

        参数:
            load: 分布荷载
            threshold_ratio: 阈值比例（默认0.1，即10%）

        返回:
            影响深度 (m)
        """
        q = load.intensity
        threshold = q * threshold_ratio

        # 二分法求解
        z_min, z_max = 0.1, 100.0

        while z_max - z_min > 0.01:
            z_mid = (z_min + z_max) / 2

            if load.shape == "circular":
                result = self.circular_uniform_load(
                    q=q,
                    R=load.width / 2,
                    r=0,
                    z=z_mid
                )
            else:
                result = self.rectangular_uniform_load(
                    q=q,
                    a=load.length / 2,
                    b=load.width / 2,
                    x=0,
                    y=0,
                    z=z_mid
                )

            if result.sigma_z > threshold:
                z_min = z_mid
            else:
                z_max = z_mid

        return (z_min + z_max) / 2

    def superpose_stresses(
        self,
        stress_results: List[StressResult]
    ) -> StressResult:
        """
        应力叠加

        将多个荷载引起的应力进行叠加。

        参数:
            stress_results: 应力结果列表

        返回:
            叠加后的应力结果
        """
        if not stress_results:
            return StressResult(position=Position(0, 0, 0))

        # 取第一个结果的位置
        pos = stress_results[0].position
        depth = stress_results[0].depth

        # 应力分量叠加
        sigma_z = sum(r.sigma_z for r in stress_results)
        sigma_x = sum(r.sigma_x for r in stress_results)
        sigma_y = sum(r.sigma_y for r in stress_results)
        tau_xz = sum(r.tau_xz for r in stress_results)
        tau_yz = sum(r.tau_yz for r in stress_results)
        tau_xy = sum(r.tau_xy for r in stress_results)

        # 计算主应力
        # 使用应力张量特征值
        stress_tensor = np.array([
            [sigma_x, tau_xy, tau_xz],
            [tau_xy, sigma_y, tau_yz],
            [tau_xz, tau_yz, sigma_z]
        ])

        eigenvalues = np.linalg.eigvalsh(stress_tensor)
        sigma_1 = np.max(eigenvalues)
        sigma_3 = np.min(eigenvalues)

        return StressResult(
            position=pos,
            sigma_z=sigma_z,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            tau_xz=tau_xz,
            tau_yz=tau_yz,
            tau_xy=tau_xy,
            sigma_1=sigma_1,
            sigma_3=sigma_3,
            depth=depth
        )
