"""
GPU加速计算模块
================

本模块提供GPU加速计算功能，支持CUDA和OpenCL后端。
当GPU不可用时，自动回退到CPU计算。

主要特性:
    - 自动检测GPU可用性
    - NumPy/CuPy无缝切换
    - 基于Numba的CUDA JIT编译
    - 内存管理和优化
    - 批处理计算支持

核心类:
    - GPUAccelerator: GPU加速器主类
    - MemoryManager: GPU内存管理器

使用示例:
    >>> from subgrade_master.core.gpu_accelerator import GPUAccelerator
    >>> gpu = GPUAccelerator()
    >>> if gpu.is_available:
    ...     result = gpu.compute_matrix_multiply(a, b)
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple, Union
from functools import wraps
from contextlib import contextmanager

import numpy as np
from loguru import logger

# 类型检查时的导入
if TYPE_CHECKING:
    import cupy as cp
    from numba import cuda

# 尝试导入GPU计算库
_CUPY_AVAILABLE = False
_NUMBA_CUDA_AVAILABLE = False

try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except ImportError:
    cp = None  # type: ignore
    logger.debug("CuPy未安装，GPU加速功能将不可用")

try:
    from numba import cuda, float64, int32
    from numba.cuda import jit as cuda_jit
    if cuda.is_available():
        _NUMBA_CUDA_AVAILABLE = True
except ImportError:
    cuda = None  # type: ignore
    cuda_jit = None  # type: ignore
    logger.debug("Numba CUDA未安装或不可用")


# 数组类型定义
ArrayType = Union[np.ndarray, "cp.ndarray"]


class MemoryManager:
    """
    GPU内存管理器

    负责管理GPU显存的分配、释放和优化，
    防止显存泄漏和碎片化。

    属性:
        max_memory_fraction: 最大显存使用比例
        cached_arrays: 缓存的数组字典
        total_allocated: 已分配的总显存大小

    方法:
        allocate: 分配GPU数组
        free: 释放GPU数组
        clear_cache: 清空缓存
        get_memory_info: 获取显存使用信息
    """

    def __init__(self, max_memory_fraction: float = 0.8):
        """
        初始化GPU内存管理器

        参数:
            max_memory_fraction: 最大显存使用比例 (0.0-1.0)
        """
        self.max_memory_fraction = max_memory_fraction
        self.cached_arrays: dict[str, Any] = {}
        self.total_allocated: int = 0

        # 配置CuPy内存池
        if _CUPY_AVAILABLE:
            self._configure_memory_pool()

    def _configure_memory_pool(self) -> None:
        """配置CuPy内存池以优化显存使用"""
        try:
            # 获取GPU总显存
            mempool = cp.get_default_memory_pool()

            # 设置显存限制
            device = cp.cuda.Device()
            total_memory = device.mem_info[1]
            max_memory = int(total_memory * self.max_memory_fraction)

            # 配置内存池
            mempool.set_limit(size=max_memory)

            logger.info(
                f"GPU内存池已配置: 总显存={total_memory / 1e9:.2f}GB, "
                f"限制={max_memory / 1e9:.2f}GB"
            )
        except Exception as e:
            logger.warning(f"配置GPU内存池失败: {e}")

    def allocate(
        self,
        shape: Tuple[int, ...],
        dtype: np.dtype = np.float64,
        name: Optional[str] = None
    ) -> "cp.ndarray":
        """
        在GPU上分配数组

        参数:
            shape: 数组形状
            dtype: 数据类型
            name: 可选的数组名称（用于缓存）

        返回:
            GPU数组

        异常:
            RuntimeError: GPU不可用时抛出
            MemoryError: 显存不足时抛出
        """
        if not _CUPY_AVAILABLE:
            raise RuntimeError("GPU不可用，无法分配GPU数组")

        try:
            array = cp.empty(shape, dtype=dtype)

            # 如果提供了名称，缓存数组
            if name:
                self.cached_arrays[name] = array

            # 更新已分配内存统计
            self.total_allocated += array.nbytes

            return array

        except cp.cuda.memory.OutOfMemoryError:
            # 尝试释放缓存后重试
            self.clear_cache()
            try:
                return cp.empty(shape, dtype=dtype)
            except cp.cuda.memory.OutOfMemoryError:
                raise MemoryError(
                    f"GPU显存不足，无法分配 {np.prod(shape) * np.dtype(dtype).itemsize / 1e6:.2f}MB"
                )

    def free(self, array: Any) -> None:
        """
        释放GPU数组

        参数:
            array: 要释放的GPU数组
        """
        if _CUPY_AVAILABLE and isinstance(array, cp.ndarray):
            # 从缓存中移除
            keys_to_remove = [
                k for k, v in self.cached_arrays.items()
                if v is array
            ]
            for key in keys_to_remove:
                del self.cached_arrays[key]

            # 更新统计
            self.total_allocated -= array.nbytes

            # 显式删除数组
            del array

            # 触发内存池回收
            cp.get_default_memory_pool().free_all_blocks()

    def clear_cache(self) -> None:
        """清空所有缓存的GPU数组"""
        if _CUPY_AVAILABLE:
            self.cached_arrays.clear()
            self.total_allocated = 0
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            logger.debug("GPU缓存已清空")

    def get_memory_info(self) -> dict[str, float]:
        """
        获取GPU显存使用信息

        返回:
            包含显存使用信息的字典：
            - total: 总显存 (GB)
            - used: 已使用显存 (GB)
            - free: 可用显存 (GB)
            - pool_used: 内存池已使用 (GB)
        """
        if not _CUPY_AVAILABLE:
            return {"total": 0, "used": 0, "free": 0, "pool_used": 0}

        try:
            device = cp.cuda.Device()
            free, total = device.mem_info
            mempool = cp.get_default_memory_pool()

            return {
                "total": total / 1e9,
                "used": (total - free) / 1e9,
                "free": free / 1e9,
                "pool_used": mempool.used_bytes() / 1e9,
            }
        except Exception:
            return {"total": 0, "used": 0, "free": 0, "pool_used": 0}


class GPUAccelerator:
    """
    GPU加速计算器

    提供统一的GPU加速计算接口，支持自动回退到CPU计算。
    封装了常用的数值计算操作，包括矩阵运算、线性代数、
    并行归约等。

    属性:
        is_available: GPU是否可用
        device_name: GPU设备名称
        memory_manager: 内存管理器
        xp: 当前使用的数组库（numpy或cupy）

    方法:
        to_gpu: 将数组传输到GPU
        to_cpu: 将数组传输到CPU
        compute_matrix_multiply: 矩阵乘法
        solve_linear_system: 求解线性方程组
        compute_eigenvalues: 计算特征值
        parallel_reduce: 并行归约操作

    使用示例:
        >>> gpu = GPUAccelerator()
        >>> a = np.random.rand(1000, 1000)
        >>> b = np.random.rand(1000, 1000)
        >>> if gpu.is_available:
        ...     result = gpu.compute_matrix_multiply(a, b)
        ... else:
        ...     result = np.dot(a, b)
    """

    def __init__(
        self,
        device_id: int = 0,
        memory_fraction: float = 0.8,
        enable_cache: bool = True
    ):
        """
        初始化GPU加速器

        参数:
            device_id: GPU设备ID
            memory_fraction: 最大显存使用比例
            enable_cache: 是否启用计算结果缓存
        """
        self._device_id = device_id
        self._enable_cache = enable_cache
        self._cache: dict[str, Any] = {}

        # 检测GPU可用性
        self._is_available = self._check_gpu_availability()

        # 初始化内存管理器
        self.memory_manager = MemoryManager(memory_fraction)

        # 选择数组库
        self.xp = cp if self._is_available and _CUPY_AVAILABLE else np

        # 记录GPU信息
        if self._is_available:
            self._log_gpu_info()

    def _check_gpu_availability(self) -> bool:
        """
        检测GPU可用性

        返回:
            GPU是否可用
        """
        if not _CUPY_AVAILABLE:
            logger.info("CuPy未安装，将使用CPU计算")
            return False

        try:
            # 尝试创建一个小数组来验证GPU可用性
            cp.cuda.Device(self._device_id).use()
            test_array = cp.array([1, 2, 3])
            del test_array
            return True
        except Exception as e:
            logger.warning(f"GPU不可用: {e}")
            return False

    def _log_gpu_info(self) -> None:
        """记录GPU设备信息"""
        try:
            device = cp.cuda.Device(self._device_id)
            props = device.attributes

            logger.info(
                f"GPU加速已启用: {device.name}, "
                f"显存={device.mem_info[1] / 1e9:.2f}GB, "
                f"计算能力={props.get('ComputeCapabilityMajor', '?')}."
                f"{props.get('ComputeCapabilityMinor', '?')}"
            )
        except Exception:
            logger.info("GPU加速已启用")

    @property
    def is_available(self) -> bool:
        """GPU是否可用"""
        return self._is_available

    @property
    def device_name(self) -> str:
        """GPU设备名称"""
        if self._is_available:
            try:
                return cp.cuda.Device(self._device_id).name
            except Exception:
                return "Unknown GPU"
        return "CPU (No GPU)"

    def to_gpu(self, array: np.ndarray) -> ArrayType:
        """
        将NumPy数组传输到GPU

        参数:
            array: NumPy数组

        返回:
            GPU数组（如果GPU可用）或原数组
        """
        if self._is_available and isinstance(array, np.ndarray):
            return cp.asarray(array)
        return array

    def to_cpu(self, array: ArrayType) -> np.ndarray:
        """
        将GPU数组传输到CPU

        参数:
            array: GPU数组或NumPy数组

        返回:
            NumPy数组
        """
        if self._is_available and _CUPY_AVAILABLE and isinstance(array, cp.ndarray):
            return cp.asnumpy(array)
        return np.asarray(array)

    def ensure_array(self, array: ArrayType) -> ArrayType:
        """
        确保数组在正确的设备上

        参数:
            array: 输入数组

        返回:
            在当前设备上的数组
        """
        if self._is_available:
            return self.to_gpu(array)
        return np.asarray(array)

    @contextmanager
    def device_context(self):
        """
        GPU设备上下文管理器

        用于确保计算在正确的GPU设备上执行。

        使用示例:
            >>> with gpu.device_context():
            ...     result = gpu.xp.dot(a, b)
        """
        if self._is_available:
            with cp.cuda.Device(self._device_id):
                yield
        else:
            yield

    def compute_matrix_multiply(
        self,
        a: ArrayType,
        b: ArrayType,
        out: Optional[ArrayType] = None
    ) -> ArrayType:
        """
        高性能矩阵乘法

        使用GPU加速计算两个矩阵的乘积。

        参数:
            a: 第一个矩阵 (m x k)
            b: 第二个矩阵 (k x n)
            out: 可选的输出数组 (m x n)

        返回:
            矩阵乘积 (m x n)
        """
        with self.device_context():
            a_dev = self.ensure_array(a)
            b_dev = self.ensure_array(b)

            if out is not None:
                out_dev = self.ensure_array(out)
                self.xp.dot(a_dev, b_dev, out=out_dev)
                return out_dev
            else:
                return self.xp.dot(a_dev, b_dev)

    def solve_linear_system(
        self,
        a: ArrayType,
        b: ArrayType,
        method: str = "direct"
    ) -> ArrayType:
        """
        求解线性方程组 Ax = b

        支持直接法和迭代法求解。

        参数:
            a: 系数矩阵 (n x n)
            b: 右端项向量 (n,) 或 (n x m)
            method: 求解方法 ("direct", "cg", "gmres")

        返回:
            解向量 x
        """
        with self.device_context():
            a_dev = self.ensure_array(a)
            b_dev = self.ensure_array(b)

            if method == "direct":
                # 直接法（LU分解）
                return self.xp.linalg.solve(a_dev, b_dev)
            elif method == "cg":
                # 共轭梯度法（适用于对称正定矩阵）
                if self._is_available:
                    from cupyx.scipy.sparse.linalg import cg
                    x, _ = cg(a_dev, b_dev)
                    return x
                else:
                    from scipy.sparse.linalg import cg
                    x, _ = cg(a_dev, b_dev)
                    return x
            elif method == "gmres":
                # GMRES法（适用于一般矩阵）
                if self._is_available:
                    from cupyx.scipy.sparse.linalg import gmres
                    x, _ = gmres(a_dev, b_dev)
                    return x
                else:
                    from scipy.sparse.linalg import gmres
                    x, _ = gmres(a_dev, b_dev)
                    return x
            else:
                raise ValueError(f"未知的求解方法: {method}")

    def compute_eigenvalues(
        self,
        a: ArrayType,
        k: Optional[int] = None,
        which: str = "LM"
    ) -> Tuple[ArrayType, ArrayType]:
        """
        计算矩阵特征值和特征向量

        参数:
            a: 输入矩阵 (n x n)
            k: 要计算的特征值数量（None表示全部）
            which: 选择哪些特征值 ("LM"最大, "SM"最小)

        返回:
            (特征值数组, 特征向量矩阵)
        """
        with self.device_context():
            a_dev = self.ensure_array(a)

            if k is None or k >= a_dev.shape[0]:
                # 计算全部特征值
                eigenvalues, eigenvectors = self.xp.linalg.eigh(a_dev)
            else:
                # 计算部分特征值（使用稀疏特征值求解器）
                if self._is_available:
                    from cupyx.scipy.sparse.linalg import eigsh
                    eigenvalues, eigenvectors = eigsh(a_dev, k=k, which=which)
                else:
                    from scipy.sparse.linalg import eigsh
                    eigenvalues, eigenvectors = eigsh(a_dev, k=k, which=which)

            return eigenvalues, eigenvectors

    def compute_svd(
        self,
        a: ArrayType,
        full_matrices: bool = False
    ) -> Tuple[ArrayType, ArrayType, ArrayType]:
        """
        计算奇异值分解

        参数:
            a: 输入矩阵 (m x n)
            full_matrices: 是否返回完整的U和Vh矩阵

        返回:
            (U, s, Vh) 奇异值分解结果
        """
        with self.device_context():
            a_dev = self.ensure_array(a)
            return self.xp.linalg.svd(a_dev, full_matrices=full_matrices)

    def compute_cholesky(self, a: ArrayType) -> ArrayType:
        """
        计算Cholesky分解

        参数:
            a: 对称正定矩阵 (n x n)

        返回:
            下三角矩阵L，满足 A = L @ L.T
        """
        with self.device_context():
            a_dev = self.ensure_array(a)
            return self.xp.linalg.cholesky(a_dev)

    def compute_lu(self, a: ArrayType) -> Tuple[ArrayType, ArrayType, ArrayType]:
        """
        计算LU分解

        参数:
            a: 输入矩阵 (m x n)

        返回:
            (P, L, U) 置换矩阵、下三角矩阵、上三角矩阵
        """
        with self.device_context():
            a_dev = self.ensure_array(a)

            if self._is_available:
                from cupyx.scipy.linalg import lu
            else:
                from scipy.linalg import lu

            return lu(a_dev)

    def parallel_reduce(
        self,
        array: ArrayType,
        operation: str = "sum",
        axis: Optional[int] = None
    ) -> ArrayType:
        """
        并行归约操作

        参数:
            array: 输入数组
            operation: 归约操作 ("sum", "prod", "max", "min", "mean")
            axis: 归约轴（None表示全局归约）

        返回:
            归约结果
        """
        with self.device_context():
            arr = self.ensure_array(array)

            operations = {
                "sum": self.xp.sum,
                "prod": self.xp.prod,
                "max": self.xp.max,
                "min": self.xp.min,
                "mean": self.xp.mean,
            }

            if operation not in operations:
                raise ValueError(f"未知的归约操作: {operation}")

            return operations[operation](arr, axis=axis)

    def compute_fft(
        self,
        array: ArrayType,
        n: Optional[int] = None,
        axis: int = -1
    ) -> ArrayType:
        """
        计算快速傅里叶变换

        参数:
            array: 输入数组
            n: 变换长度
            axis: 变换轴

        返回:
            FFT结果
        """
        with self.device_context():
            arr = self.ensure_array(array)
            return self.xp.fft.fft(arr, n=n, axis=axis)

    def compute_ifft(
        self,
        array: ArrayType,
        n: Optional[int] = None,
        axis: int = -1
    ) -> ArrayType:
        """
        计算逆快速傅里叶变换

        参数:
            array: 输入数组
            n: 变换长度
            axis: 变换轴

        返回:
            IFFT结果
        """
        with self.device_context():
            arr = self.ensure_array(array)
            return self.xp.fft.ifft(arr, n=n, axis=axis)

    def batch_matrix_multiply(
        self,
        a: ArrayType,
        b: ArrayType,
        batch_size: int = 1000
    ) -> ArrayType:
        """
        批处理矩阵乘法

        对于超大矩阵，分批处理以避免内存溢出。

        参数:
            a: 第一个矩阵
            b: 第二个矩阵
            batch_size: 批次大小

        返回:
            矩阵乘积
        """
        m, k = a.shape
        _, n = b.shape

        # 如果矩阵足够小，直接计算
        if m <= batch_size and n <= batch_size:
            return self.compute_matrix_multiply(a, b)

        # 分批计算
        result = self.xp.zeros((m, n), dtype=a.dtype)

        with self.device_context():
            a_dev = self.ensure_array(a)
            b_dev = self.ensure_array(b)

            for i in range(0, m, batch_size):
                end_i = min(i + batch_size, m)
                a_batch = a_dev[i:end_i, :]

                for j in range(0, n, batch_size):
                    end_j = min(j + batch_size, n)
                    b_batch = b_dev[:, j:end_j]

                    result[i:end_i, j:end_j] = self.xp.dot(a_batch, b_batch)

        return result

    def synchronize(self) -> None:
        """同步GPU操作，等待所有计算完成"""
        if self._is_available:
            cp.cuda.Device(self._device_id).synchronize()

    def clear_cache(self) -> None:
        """清空计算缓存和GPU内存"""
        self._cache.clear()
        self.memory_manager.clear_cache()

    def get_stats(self) -> dict[str, Any]:
        """
        获取GPU使用统计信息

        返回:
            包含GPU使用信息的字典
        """
        memory_info = self.memory_manager.get_memory_info()

        return {
            "is_available": self._is_available,
            "device_name": self.device_name,
            "device_id": self._device_id,
            "memory": memory_info,
            "cache_enabled": self._enable_cache,
            "cache_size": len(self._cache),
        }


def gpu_accelerated(func: Callable) -> Callable:
    """
    GPU加速装饰器

    自动将函数参数转移到GPU并在GPU上执行计算。

    参数:
        func: 要加速的函数

    返回:
        加速后的函数

    使用示例:
        @gpu_accelerated
        def my_compute(a, b):
            return a @ b
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        gpu = GPUAccelerator()

        if gpu.is_available:
            # 转换参数到GPU
            gpu_args = [
                gpu.to_gpu(arg) if isinstance(arg, np.ndarray) else arg
                for arg in args
            ]
            gpu_kwargs = {
                k: gpu.to_gpu(v) if isinstance(v, np.ndarray) else v
                for k, v in kwargs.items()
            }

            # 执行计算
            result = func(*gpu_args, **gpu_kwargs)

            # 转换结果到CPU
            if _CUPY_AVAILABLE and isinstance(result, cp.ndarray):
                return gpu.to_cpu(result)
            return result
        else:
            return func(*args, **kwargs)

    return wrapper


# 创建全局GPU加速器实例
_global_gpu: Optional[GPUAccelerator] = None


def get_gpu_accelerator() -> GPUAccelerator:
    """
    获取全局GPU加速器实例

    返回:
        GPUAccelerator实例
    """
    global _global_gpu
    if _global_gpu is None:
        _global_gpu = GPUAccelerator()
    return _global_gpu
