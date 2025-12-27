"""
高性能计算引擎模块
==================

本模块是SubgradeMaster的核心计算引擎，提供统一的数值计算接口。
自动选择最优计算后端（CPU/GPU），支持并行计算和缓存优化。

主要特性:
    - 自动检测并选择最优计算后端
    - 支持NumPy/CuPy/Numba无缝切换
    - 集成GPU加速和多核并行
    - 计算结果缓存机制
    - 精度控制和误差处理

核心类:
    - ComputeEngine: 计算引擎主类

关键方法:
    - solve_linear_system: 求解线性方程组
    - compute_stress: 计算应力场
    - compute_strain: 计算应变场
    - integrate: 数值积分
    - differentiate: 数值微分

使用示例:
    >>> from subgrade_master.core.engine import ComputeEngine
    >>> engine = ComputeEngine()
    >>> result = engine.solve_linear_system(K, F)
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)
from collections import OrderedDict
import threading

import numpy as np
from scipy import linalg, integrate, interpolate
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import spsolve, cg, gmres
from loguru import logger

from subgrade_master.core.config import get_settings, ComputeBackend
from subgrade_master.core.gpu_accelerator import GPUAccelerator, get_gpu_accelerator
from subgrade_master.core.parallel import ParallelExecutor, get_parallel_executor
from subgrade_master.core.validators import DataValidator
from subgrade_master.core.constants import CONVERGENCE_TOLERANCES, MAX_ITERATIONS

# 类型别名
ArrayType = np.ndarray
MatrixType = Union[np.ndarray, csr_matrix]


class LRUCache:
    """
    线程安全的LRU缓存

    用于缓存计算结果，避免重复计算。

    属性:
        max_size: 最大缓存条目数
        max_memory_mb: 最大缓存内存（MB）
    """

    def __init__(self, max_size: int = 1000, max_memory_mb: int = 512):
        """
        初始化LRU缓存

        参数:
            max_size: 最大缓存条目数
            max_memory_mb: 最大缓存内存（MB）
        """
        self.max_size = max_size
        self.max_memory_mb = max_memory_mb
        self._cache: OrderedDict[str, Tuple[Any, int]] = OrderedDict()
        self._current_memory = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def _compute_key(self, *args, **kwargs) -> str:
        """计算缓存键"""
        key_parts = []
        for arg in args:
            if isinstance(arg, np.ndarray):
                key_parts.append(hashlib.md5(arg.tobytes()).hexdigest())
            else:
                key_parts.append(str(arg))
        for k, v in sorted(kwargs.items()):
            if isinstance(v, np.ndarray):
                key_parts.append(f"{k}:{hashlib.md5(v.tobytes()).hexdigest()}")
            else:
                key_parts.append(f"{k}:{v}")
        return "|".join(key_parts)

    def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        with self._lock:
            if key in self._cache:
                # 移动到末尾（最近使用）
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key][0]
            self._misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        """设置缓存值"""
        with self._lock:
            # 计算值的内存大小
            if isinstance(value, np.ndarray):
                size = value.nbytes
            else:
                size = 1024  # 默认1KB

            size_mb = size / (1024 * 1024)

            # 检查是否需要清理缓存
            while (len(self._cache) >= self.max_size or
                   self._current_memory + size_mb > self.max_memory_mb):
                if not self._cache:
                    break
                # 移除最旧的条目
                _, (_, old_size) = self._cache.popitem(last=False)
                self._current_memory -= old_size / (1024 * 1024)

            self._cache[key] = (value, size)
            self._current_memory += size_mb

    def clear(self) -> None:
        """清空缓存"""
        with self._lock:
            self._cache.clear()
            self._current_memory = 0
            self._hits = 0
            self._misses = 0

    @property
    def hit_rate(self) -> float:
        """缓存命中率"""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def stats(self) -> dict:
        """缓存统计信息"""
        return {
            "size": len(self._cache),
            "memory_mb": self._current_memory,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
        }


class ComputeEngine:
    """
    高性能计算引擎

    SubgradeMaster的核心计算组件，提供统一的数值计算接口。
    自动选择最优计算后端，支持GPU加速和并行计算。

    属性:
        backend: 当前计算后端
        gpu: GPU加速器
        parallel: 并行执行器
        validator: 数据验证器
        cache: 计算缓存

    核心方法:
        solve_linear_system: 求解线性方程组
        compute_eigenvalues: 计算特征值
        integrate_trapz: 梯形积分
        integrate_simpson: Simpson积分
        interpolate_1d: 一维插值
        interpolate_2d: 二维插值
        compute_gradient: 计算梯度
        compute_divergence: 计算散度

    使用示例:
        >>> engine = ComputeEngine()
        >>> x = engine.solve_linear_system(A, b)
        >>> strain = engine.compute_strain(displacement, mesh)
    """

    def __init__(
        self,
        backend: Optional[ComputeBackend] = None,
        enable_cache: bool = True,
        cache_size_mb: int = 512
    ):
        """
        初始化计算引擎

        参数:
            backend: 计算后端（None表示自动选择）
            enable_cache: 是否启用计算缓存
            cache_size_mb: 缓存大小（MB）
        """
        settings = get_settings()

        # 确定计算后端
        if backend is None:
            backend = settings.compute.backend

        self._backend = self._select_backend(backend)

        # 初始化GPU加速器
        self.gpu = get_gpu_accelerator()

        # 初始化并行执行器
        self.parallel = get_parallel_executor()

        # 初始化数据验证器
        self.validator = DataValidator()

        # 初始化缓存
        self._enable_cache = enable_cache
        self._cache = LRUCache(max_memory_mb=cache_size_mb) if enable_cache else None

        # 数组库选择
        self.xp = self.gpu.xp if self._backend == ComputeBackend.GPU else np

        # 精度设置
        self.dtype = getattr(np, settings.compute.precision)

        logger.info(
            f"计算引擎已初始化: 后端={self._backend.value}, "
            f"GPU可用={self.gpu.is_available}, "
            f"缓存={'启用' if enable_cache else '禁用'}"
        )

    def _select_backend(self, backend: ComputeBackend) -> ComputeBackend:
        """
        选择最优计算后端

        参数:
            backend: 请求的后端

        返回:
            实际使用的后端
        """
        if backend == ComputeBackend.AUTO:
            gpu = get_gpu_accelerator()
            if gpu.is_available:
                logger.info("自动选择GPU后端")
                return ComputeBackend.GPU
            else:
                logger.info("GPU不可用，使用CPU后端")
                return ComputeBackend.CPU
        return backend

    @property
    def backend(self) -> ComputeBackend:
        """当前计算后端"""
        return self._backend

    def _get_cache_key(self, func_name: str, *args, **kwargs) -> str:
        """生成缓存键"""
        return f"{func_name}:{self._cache._compute_key(*args, **kwargs)}"

    def _try_cache(
        self,
        func_name: str,
        func: Callable,
        *args,
        **kwargs
    ) -> Any:
        """
        尝试从缓存获取结果，否则计算并缓存

        参数:
            func_name: 函数名称
            func: 计算函数
            *args, **kwargs: 函数参数

        返回:
            计算结果
        """
        if not self._enable_cache or self._cache is None:
            return func(*args, **kwargs)

        key = self._get_cache_key(func_name, *args, **kwargs)
        result = self._cache.get(key)

        if result is not None:
            logger.debug(f"缓存命中: {func_name}")
            return result

        result = func(*args, **kwargs)
        self._cache.set(key, result)
        return result

    def solve_linear_system(
        self,
        A: MatrixType,
        b: ArrayType,
        method: str = "auto",
        tol: float = 1e-10,
        maxiter: int = 1000
    ) -> ArrayType:
        """
        求解线性方程组 Ax = b

        支持稠密矩阵和稀疏矩阵，自动选择最优求解方法。

        参数:
            A: 系数矩阵 (n x n)
            b: 右端项向量 (n,) 或 (n x m)
            method: 求解方法
                - "auto": 自动选择
                - "direct": 直接法（LU分解）
                - "cg": 共轭梯度法
                - "gmres": GMRES法
            tol: 迭代收敛容差
            maxiter: 最大迭代次数

        返回:
            解向量 x

        异常:
            ValueError: 输入参数无效
            np.linalg.LinAlgError: 矩阵奇异或算法不收敛
        """
        # 输入验证
        A = np.asarray(A) if not issparse(A) else A
        b = np.asarray(b, dtype=self.dtype)

        if A.shape[0] != A.shape[1]:
            raise ValueError(f"系数矩阵必须是方阵，当前形状: {A.shape}")

        if A.shape[0] != b.shape[0]:
            raise ValueError(
                f"矩阵和向量维度不匹配: A={A.shape}, b={b.shape}"
            )

        # 自动选择方法
        if method == "auto":
            n = A.shape[0]
            if issparse(A):
                # 稀疏矩阵
                if n < 5000:
                    method = "direct"
                else:
                    method = "cg"
            else:
                # 稠密矩阵
                if n < 1000:
                    method = "direct"
                else:
                    method = "gmres"

        logger.debug(f"求解线性方程组: 维度={A.shape[0]}, 方法={method}")

        # 尝试使用GPU加速
        if self._backend == ComputeBackend.GPU and not issparse(A):
            try:
                return self.gpu.solve_linear_system(A, b, method="direct")
            except Exception as e:
                logger.warning(f"GPU求解失败，回退到CPU: {e}")

        # CPU求解
        if method == "direct":
            if issparse(A):
                return spsolve(A, b)
            else:
                return linalg.solve(A, b)
        elif method == "cg":
            if not issparse(A):
                A = csr_matrix(A)
            x, info = cg(A, b, tol=tol, maxiter=maxiter)
            if info != 0:
                logger.warning(f"CG方法未完全收敛: info={info}")
            return x
        elif method == "gmres":
            if not issparse(A):
                A = csr_matrix(A)
            x, info = gmres(A, b, tol=tol, maxiter=maxiter)
            if info != 0:
                logger.warning(f"GMRES方法未完全收敛: info={info}")
            return x
        else:
            raise ValueError(f"未知的求解方法: {method}")

    def compute_eigenvalues(
        self,
        A: ArrayType,
        k: Optional[int] = None,
        which: str = "SM"
    ) -> Tuple[ArrayType, ArrayType]:
        """
        计算矩阵特征值和特征向量

        参数:
            A: 输入矩阵 (n x n)
            k: 要计算的特征值数量（None表示全部）
            which: 选择哪些特征值
                - "SM": 最小特征值
                - "LM": 最大特征值
                - "SA": 代数最小
                - "LA": 代数最大

        返回:
            (特征值数组, 特征向量矩阵)
        """
        A = np.asarray(A, dtype=self.dtype)

        if self._backend == ComputeBackend.GPU:
            try:
                return self.gpu.compute_eigenvalues(A, k, which)
            except Exception as e:
                logger.warning(f"GPU特征值计算失败，回退到CPU: {e}")

        if k is None or k >= A.shape[0]:
            eigenvalues, eigenvectors = linalg.eigh(A)
        else:
            from scipy.sparse.linalg import eigsh
            eigenvalues, eigenvectors = eigsh(A, k=k, which=which)

        return eigenvalues, eigenvectors

    def compute_svd(
        self,
        A: ArrayType,
        full_matrices: bool = False
    ) -> Tuple[ArrayType, ArrayType, ArrayType]:
        """
        计算奇异值分解 A = U @ S @ Vh

        参数:
            A: 输入矩阵 (m x n)
            full_matrices: 是否返回完整的U和Vh矩阵

        返回:
            (U, s, Vh) 奇异值分解结果
        """
        A = np.asarray(A, dtype=self.dtype)

        if self._backend == ComputeBackend.GPU:
            try:
                return self.gpu.compute_svd(A, full_matrices)
            except Exception as e:
                logger.warning(f"GPU SVD计算失败，回退到CPU: {e}")

        return linalg.svd(A, full_matrices=full_matrices)

    def compute_cholesky(self, A: ArrayType) -> ArrayType:
        """
        计算Cholesky分解 A = L @ L.T

        参数:
            A: 对称正定矩阵 (n x n)

        返回:
            下三角矩阵L
        """
        A = np.asarray(A, dtype=self.dtype)

        if self._backend == ComputeBackend.GPU:
            try:
                return self.gpu.compute_cholesky(A)
            except Exception as e:
                logger.warning(f"GPU Cholesky分解失败，回退到CPU: {e}")

        return linalg.cholesky(A, lower=True)

    def integrate_trapz(
        self,
        y: ArrayType,
        x: Optional[ArrayType] = None,
        dx: float = 1.0,
        axis: int = -1
    ) -> Union[float, ArrayType]:
        """
        梯形法则数值积分

        参数:
            y: 被积函数值
            x: x坐标（可选）
            dx: 间隔（当x未指定时使用）
            axis: 积分轴

        返回:
            积分结果
        """
        y = np.asarray(y, dtype=self.dtype)
        if x is not None:
            x = np.asarray(x, dtype=self.dtype)

        return np.trapz(y, x=x, dx=dx, axis=axis)

    def integrate_simpson(
        self,
        y: ArrayType,
        x: Optional[ArrayType] = None,
        dx: float = 1.0,
        axis: int = -1
    ) -> Union[float, ArrayType]:
        """
        Simpson法则数值积分

        参数:
            y: 被积函数值
            x: x坐标（可选）
            dx: 间隔（当x未指定时使用）
            axis: 积分轴

        返回:
            积分结果
        """
        y = np.asarray(y, dtype=self.dtype)
        if x is not None:
            x = np.asarray(x, dtype=self.dtype)
            return integrate.simpson(y, x=x, axis=axis)
        return integrate.simpson(y, dx=dx, axis=axis)

    def integrate_quad(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs
    ) -> Tuple[float, float]:
        """
        自适应高斯积分

        参数:
            func: 被积函数
            a: 积分下限
            b: 积分上限
            **kwargs: 传递给scipy.integrate.quad的参数

        返回:
            (积分值, 误差估计)
        """
        return integrate.quad(func, a, b, **kwargs)

    def integrate_dblquad(
        self,
        func: Callable[[float, float], float],
        a: float,
        b: float,
        gfun: Callable[[float], float],
        hfun: Callable[[float], float],
        **kwargs
    ) -> Tuple[float, float]:
        """
        二重积分

        参数:
            func: 被积函数 f(y, x)
            a, b: x的积分限
            gfun, hfun: y的积分限函数

        返回:
            (积分值, 误差估计)
        """
        return integrate.dblquad(func, a, b, gfun, hfun, **kwargs)

    def interpolate_1d(
        self,
        x: ArrayType,
        y: ArrayType,
        kind: str = "cubic"
    ) -> Callable[[ArrayType], ArrayType]:
        """
        创建一维插值函数

        参数:
            x: x坐标
            y: y值
            kind: 插值类型 ("linear", "cubic", "quadratic")

        返回:
            插值函数
        """
        x = np.asarray(x, dtype=self.dtype)
        y = np.asarray(y, dtype=self.dtype)
        return interpolate.interp1d(x, y, kind=kind, fill_value="extrapolate")

    def interpolate_2d(
        self,
        x: ArrayType,
        y: ArrayType,
        z: ArrayType,
        kind: str = "cubic"
    ) -> Callable[[ArrayType, ArrayType], ArrayType]:
        """
        创建二维插值函数

        参数:
            x: x坐标
            y: y坐标
            z: z值 (2D数组)
            kind: 插值类型

        返回:
            插值函数
        """
        x = np.asarray(x, dtype=self.dtype)
        y = np.asarray(y, dtype=self.dtype)
        z = np.asarray(z, dtype=self.dtype)
        return interpolate.interp2d(x, y, z, kind=kind)

    def interpolate_spline(
        self,
        x: ArrayType,
        y: ArrayType,
        k: int = 3,
        s: float = 0.0
    ) -> interpolate.UnivariateSpline:
        """
        创建样条插值

        参数:
            x: x坐标
            y: y值
            k: 样条阶数 (1-5)
            s: 平滑因子

        返回:
            样条插值对象
        """
        x = np.asarray(x, dtype=self.dtype)
        y = np.asarray(y, dtype=self.dtype)
        return interpolate.UnivariateSpline(x, y, k=k, s=s)

    def compute_gradient(
        self,
        f: ArrayType,
        *varargs,
        axis: Optional[int] = None,
        edge_order: int = 1
    ) -> Union[ArrayType, List[ArrayType]]:
        """
        计算梯度

        参数:
            f: 输入数组
            *varargs: 各维度的坐标或间隔
            axis: 计算轴（None表示所有轴）
            edge_order: 边界精度阶数

        返回:
            梯度数组或列表
        """
        f = np.asarray(f, dtype=self.dtype)
        return np.gradient(f, *varargs, axis=axis, edge_order=edge_order)

    def compute_divergence(
        self,
        fx: ArrayType,
        fy: ArrayType,
        dx: float = 1.0,
        dy: float = 1.0
    ) -> ArrayType:
        """
        计算二维散度 div(F) = df_x/dx + df_y/dy

        参数:
            fx: x方向分量
            fy: y方向分量
            dx: x方向间隔
            dy: y方向间隔

        返回:
            散度场
        """
        fx = np.asarray(fx, dtype=self.dtype)
        fy = np.asarray(fy, dtype=self.dtype)

        dfx_dx = np.gradient(fx, dx, axis=1)
        dfy_dy = np.gradient(fy, dy, axis=0)

        return dfx_dx + dfy_dy

    def compute_curl(
        self,
        fx: ArrayType,
        fy: ArrayType,
        dx: float = 1.0,
        dy: float = 1.0
    ) -> ArrayType:
        """
        计算二维旋度 curl(F) = df_y/dx - df_x/dy

        参数:
            fx: x方向分量
            fy: y方向分量
            dx: x方向间隔
            dy: y方向间隔

        返回:
            旋度场
        """
        fx = np.asarray(fx, dtype=self.dtype)
        fy = np.asarray(fy, dtype=self.dtype)

        dfy_dx = np.gradient(fy, dx, axis=1)
        dfx_dy = np.gradient(fx, dy, axis=0)

        return dfy_dx - dfx_dy

    def compute_laplacian(
        self,
        f: ArrayType,
        dx: float = 1.0,
        dy: Optional[float] = None
    ) -> ArrayType:
        """
        计算拉普拉斯算子 ∇²f

        参数:
            f: 输入标量场
            dx: x方向间隔
            dy: y方向间隔（None表示与dx相同）

        返回:
            拉普拉斯场
        """
        f = np.asarray(f, dtype=self.dtype)
        if dy is None:
            dy = dx

        if f.ndim == 1:
            # 一维情况
            d2f_dx2 = np.gradient(np.gradient(f, dx), dx)
            return d2f_dx2
        elif f.ndim == 2:
            # 二维情况
            d2f_dx2 = np.gradient(np.gradient(f, dx, axis=1), dx, axis=1)
            d2f_dy2 = np.gradient(np.gradient(f, dy, axis=0), dy, axis=0)
            return d2f_dx2 + d2f_dy2
        else:
            raise ValueError(f"不支持的维度: {f.ndim}")

    def gauss_legendre_quadrature(
        self,
        func: Callable[[ArrayType], ArrayType],
        a: float,
        b: float,
        n: int = 5
    ) -> float:
        """
        高斯-勒让德积分

        参数:
            func: 被积函数
            a: 积分下限
            b: 积分上限
            n: 积分点数

        返回:
            积分结果
        """
        # 获取高斯点和权重
        x, w = np.polynomial.legendre.leggauss(n)

        # 变换到[a, b]区间
        x_transformed = 0.5 * (b - a) * x + 0.5 * (a + b)
        w_transformed = 0.5 * (b - a) * w

        # 计算积分
        return float(np.sum(w_transformed * func(x_transformed)))

    def newton_raphson(
        self,
        func: Callable[[float], float],
        dfunc: Callable[[float], float],
        x0: float,
        tol: float = 1e-10,
        maxiter: int = 100
    ) -> Tuple[float, int, bool]:
        """
        Newton-Raphson迭代法求根

        参数:
            func: 目标函数
            dfunc: 导数函数
            x0: 初始值
            tol: 收敛容差
            maxiter: 最大迭代次数

        返回:
            (根, 迭代次数, 是否收敛)
        """
        x = x0
        for i in range(maxiter):
            fx = func(x)
            if abs(fx) < tol:
                return x, i + 1, True

            dfx = dfunc(x)
            if abs(dfx) < 1e-15:
                logger.warning("Newton-Raphson: 导数接近零")
                return x, i + 1, False

            x_new = x - fx / dfx
            if abs(x_new - x) < tol:
                return x_new, i + 1, True

            x = x_new

        return x, maxiter, False

    def matrix_multiply(
        self,
        A: ArrayType,
        B: ArrayType
    ) -> ArrayType:
        """
        矩阵乘法

        参数:
            A: 第一个矩阵
            B: 第二个矩阵

        返回:
            矩阵乘积
        """
        A = np.asarray(A, dtype=self.dtype)
        B = np.asarray(B, dtype=self.dtype)

        if self._backend == ComputeBackend.GPU:
            try:
                return self.gpu.compute_matrix_multiply(A, B)
            except Exception as e:
                logger.warning(f"GPU矩阵乘法失败，回退到CPU: {e}")

        return np.dot(A, B)

    def batch_solve(
        self,
        matrices: List[ArrayType],
        vectors: List[ArrayType],
        parallel: bool = True
    ) -> List[ArrayType]:
        """
        批量求解多个线性方程组

        参数:
            matrices: 系数矩阵列表
            vectors: 右端项向量列表
            parallel: 是否并行计算

        返回:
            解向量列表
        """
        if len(matrices) != len(vectors):
            raise ValueError("矩阵和向量数量不匹配")

        def solve_one(args):
            A, b = args
            return self.solve_linear_system(A, b)

        if parallel and len(matrices) > 1:
            return self.parallel.map(solve_one, zip(matrices, vectors))
        else:
            return [solve_one((A, b)) for A, b in zip(matrices, vectors)]

    def clear_cache(self) -> None:
        """清空计算缓存"""
        if self._cache is not None:
            self._cache.clear()
            logger.debug("计算缓存已清空")

    def get_stats(self) -> dict:
        """获取计算引擎统计信息"""
        stats = {
            "backend": self._backend.value,
            "gpu_available": self.gpu.is_available,
            "gpu_device": self.gpu.device_name,
            "dtype": str(self.dtype),
            "cache_enabled": self._enable_cache,
        }

        if self._cache is not None:
            stats["cache"] = self._cache.stats

        return stats


# 创建全局计算引擎实例
_global_engine: Optional[ComputeEngine] = None


def get_compute_engine() -> ComputeEngine:
    """
    获取全局计算引擎实例

    返回:
        ComputeEngine实例
    """
    global _global_engine
    if _global_engine is None:
        _global_engine = ComputeEngine()
    return _global_engine
