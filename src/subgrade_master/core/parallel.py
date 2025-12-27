"""
并行计算执行模块
================

本模块提供CPU多核并行计算功能，支持多进程和多线程模式。
集成了任务分发、负载均衡、结果聚合等功能。

主要特性:
    - 自动检测CPU核心数
    - 支持多进程/多线程执行
    - 任务分块和负载均衡
    - 进度追踪和错误处理
    - 基于Numba的向量化和JIT编译

核心类:
    - ParallelExecutor: 并行执行器主类
    - TaskDistributor: 任务分发器
    - ResultAggregator: 结果聚合器

使用示例:
    >>> from subgrade_master.core.parallel import ParallelExecutor
    >>> executor = ParallelExecutor(num_workers=4)
    >>> results = executor.map(my_function, data_chunks)
"""

from __future__ import annotations

import os
import multiprocessing as mp
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    Future,
)
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import (
    Any,
    Callable,
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)
from contextlib import contextmanager
import threading
import queue

import numpy as np
from loguru import logger

# 尝试导入Numba
try:
    from numba import jit, prange, vectorize, guvectorize
    from numba import float64, int32, int64, boolean
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    logger.debug("Numba未安装，JIT加速功能将不可用")

# 类型变量
T = TypeVar("T")
R = TypeVar("R")


class ExecutorType(str, Enum):
    """
    执行器类型枚举

    PROCESS: 多进程执行（适用于CPU密集型任务）
    THREAD: 多线程执行（适用于IO密集型任务）
    """
    PROCESS = "process"
    THREAD = "thread"


@dataclass
class TaskResult(Generic[R]):
    """
    任务执行结果数据类

    属性:
        task_id: 任务ID
        success: 是否成功
        result: 执行结果
        error: 错误信息（如果失败）
        execution_time: 执行时间（秒）
    """
    task_id: int
    success: bool
    result: Optional[R]
    error: Optional[str]
    execution_time: float


@dataclass
class ChunkInfo:
    """
    数据分块信息

    属性:
        chunk_id: 分块ID
        start_index: 起始索引
        end_index: 结束索引
        size: 分块大小
    """
    chunk_id: int
    start_index: int
    end_index: int
    size: int


class TaskDistributor:
    """
    任务分发器

    负责将大型任务分解为小块并分发给工作进程。

    属性:
        num_workers: 工作进程数
        chunk_size: 默认分块大小
    """

    def __init__(
        self,
        num_workers: int = -1,
        chunk_size: Optional[int] = None
    ):
        """
        初始化任务分发器

        参数:
            num_workers: 工作进程数，-1表示自动检测
            chunk_size: 分块大小，None表示自动计算
        """
        if num_workers == -1:
            self.num_workers = max(1, mp.cpu_count() - 1)
        else:
            self.num_workers = max(1, num_workers)

        self.chunk_size = chunk_size

    def calculate_chunk_size(self, data_size: int) -> int:
        """
        计算最优分块大小

        根据数据大小和工作进程数计算最优的分块大小，
        以实现负载均衡。

        参数:
            data_size: 数据总大小

        返回:
            最优分块大小
        """
        if self.chunk_size is not None:
            return self.chunk_size

        # 默认分块策略：每个工作进程处理至少2个块
        optimal_chunks = self.num_workers * 2
        chunk_size = max(1, data_size // optimal_chunks)

        # 限制分块大小范围
        chunk_size = min(chunk_size, 100000)  # 最大10万
        chunk_size = max(chunk_size, 100)     # 最小100

        return chunk_size

    def split_data(
        self,
        data: Union[np.ndarray, Sequence[T]],
        chunk_size: Optional[int] = None
    ) -> List[Tuple[ChunkInfo, Any]]:
        """
        将数据分割为多个块

        参数:
            data: 输入数据
            chunk_size: 分块大小（可选）

        返回:
            分块列表，每个元素为 (分块信息, 数据块)
        """
        data_size = len(data)
        actual_chunk_size = chunk_size or self.calculate_chunk_size(data_size)

        chunks = []
        chunk_id = 0

        for start in range(0, data_size, actual_chunk_size):
            end = min(start + actual_chunk_size, data_size)
            chunk_info = ChunkInfo(
                chunk_id=chunk_id,
                start_index=start,
                end_index=end,
                size=end - start
            )

            if isinstance(data, np.ndarray):
                chunk_data = data[start:end]
            else:
                chunk_data = data[start:end]

            chunks.append((chunk_info, chunk_data))
            chunk_id += 1

        logger.debug(
            f"数据已分割: 总大小={data_size}, "
            f"分块数={len(chunks)}, 分块大小={actual_chunk_size}"
        )

        return chunks

    def split_array(
        self,
        array: np.ndarray,
        axis: int = 0
    ) -> List[Tuple[ChunkInfo, np.ndarray]]:
        """
        沿指定轴分割NumPy数组

        参数:
            array: NumPy数组
            axis: 分割轴

        返回:
            分块列表
        """
        data_size = array.shape[axis]
        chunk_size = self.calculate_chunk_size(data_size)

        # 计算分割点
        splits = list(range(chunk_size, data_size, chunk_size))
        sub_arrays = np.array_split(array, len(splits) + 1, axis=axis)

        chunks = []
        start = 0

        for idx, sub_array in enumerate(sub_arrays):
            size = sub_array.shape[axis]
            chunk_info = ChunkInfo(
                chunk_id=idx,
                start_index=start,
                end_index=start + size,
                size=size
            )
            chunks.append((chunk_info, sub_array))
            start += size

        return chunks


class ResultAggregator(Generic[R]):
    """
    结果聚合器

    负责收集和合并并行任务的执行结果。

    属性:
        results: 结果列表
        errors: 错误列表
    """

    def __init__(self):
        """初始化结果聚合器"""
        self.results: List[TaskResult[R]] = []
        self._lock = threading.Lock()

    def add_result(self, result: TaskResult[R]) -> None:
        """
        添加任务结果

        参数:
            result: 任务执行结果
        """
        with self._lock:
            self.results.append(result)

    def get_successful_results(self) -> List[R]:
        """
        获取所有成功的结果

        返回:
            成功结果列表
        """
        return [
            r.result for r in sorted(self.results, key=lambda x: x.task_id)
            if r.success and r.result is not None
        ]

    def get_errors(self) -> List[Tuple[int, str]]:
        """
        获取所有错误

        返回:
            (任务ID, 错误信息) 列表
        """
        return [
            (r.task_id, r.error) for r in self.results
            if not r.success and r.error is not None
        ]

    def aggregate_arrays(self, axis: int = 0) -> np.ndarray:
        """
        合并NumPy数组结果

        参数:
            axis: 合并轴

        返回:
            合并后的数组
        """
        successful = self.get_successful_results()
        if not successful:
            raise ValueError("没有成功的结果可供合并")

        return np.concatenate(successful, axis=axis)

    def aggregate_sum(self) -> R:
        """
        对数值结果求和

        返回:
            求和结果
        """
        successful = self.get_successful_results()
        if not successful:
            raise ValueError("没有成功的结果可供求和")

        return sum(successful)  # type: ignore

    @property
    def success_count(self) -> int:
        """成功任务数"""
        return sum(1 for r in self.results if r.success)

    @property
    def failure_count(self) -> int:
        """失败任务数"""
        return sum(1 for r in self.results if not r.success)

    @property
    def total_count(self) -> int:
        """总任务数"""
        return len(self.results)


class ParallelExecutor:
    """
    并行计算执行器

    提供统一的并行计算接口，支持多进程和多线程模式。

    属性:
        num_workers: 工作进程/线程数
        executor_type: 执行器类型
        distributor: 任务分发器

    方法:
        map: 并行映射操作
        starmap: 并行星图操作
        apply: 并行应用函数
        reduce: 并行归约操作

    使用示例:
        >>> executor = ParallelExecutor(num_workers=4)
        >>> results = executor.map(square, range(1000))
    """

    def __init__(
        self,
        num_workers: int = -1,
        executor_type: ExecutorType = ExecutorType.PROCESS,
        chunk_size: Optional[int] = None,
        show_progress: bool = True
    ):
        """
        初始化并行执行器

        参数:
            num_workers: 工作进程/线程数，-1表示自动检测
            executor_type: 执行器类型（进程/线程）
            chunk_size: 任务分块大小
            show_progress: 是否显示进度
        """
        if num_workers == -1:
            self.num_workers = max(1, mp.cpu_count() - 1)
        else:
            self.num_workers = max(1, num_workers)

        self.executor_type = executor_type
        self.show_progress = show_progress
        self.distributor = TaskDistributor(self.num_workers, chunk_size)

        logger.info(
            f"并行执行器已初始化: 类型={executor_type.value}, "
            f"工作进程数={self.num_workers}"
        )

    @contextmanager
    def _get_executor(self):
        """获取执行器上下文管理器"""
        if self.executor_type == ExecutorType.PROCESS:
            executor = ProcessPoolExecutor(max_workers=self.num_workers)
        else:
            executor = ThreadPoolExecutor(max_workers=self.num_workers)

        try:
            yield executor
        finally:
            executor.shutdown(wait=True)

    def map(
        self,
        func: Callable[[T], R],
        iterable: Iterable[T],
        timeout: Optional[float] = None
    ) -> List[R]:
        """
        并行映射操作

        对可迭代对象的每个元素应用函数。

        参数:
            func: 要应用的函数
            iterable: 输入可迭代对象
            timeout: 超时时间（秒）

        返回:
            结果列表
        """
        items = list(iterable)
        if not items:
            return []

        aggregator: ResultAggregator[R] = ResultAggregator()

        with self._get_executor() as executor:
            futures: dict[Future, int] = {}

            for idx, item in enumerate(items):
                future = executor.submit(self._execute_task, func, item, idx)
                futures[future] = idx

            for future in as_completed(futures, timeout=timeout):
                task_id = futures[future]
                try:
                    result = future.result()
                    aggregator.add_result(result)
                except Exception as e:
                    aggregator.add_result(TaskResult(
                        task_id=task_id,
                        success=False,
                        result=None,
                        error=str(e),
                        execution_time=0.0
                    ))

        if aggregator.failure_count > 0:
            errors = aggregator.get_errors()
            logger.warning(
                f"并行执行完成，{aggregator.failure_count}个任务失败: "
                f"{errors[:3]}{'...' if len(errors) > 3 else ''}"
            )

        return aggregator.get_successful_results()

    def _execute_task(
        self,
        func: Callable[[T], R],
        item: T,
        task_id: int
    ) -> TaskResult[R]:
        """执行单个任务"""
        import time
        start_time = time.time()

        try:
            result = func(item)
            return TaskResult(
                task_id=task_id,
                success=True,
                result=result,
                error=None,
                execution_time=time.time() - start_time
            )
        except Exception as e:
            return TaskResult(
                task_id=task_id,
                success=False,
                result=None,
                error=str(e),
                execution_time=time.time() - start_time
            )

    def starmap(
        self,
        func: Callable[..., R],
        iterable: Iterable[Tuple[Any, ...]],
        timeout: Optional[float] = None
    ) -> List[R]:
        """
        并行星图操作

        对可迭代对象的每个元组应用函数，元组元素作为函数参数。

        参数:
            func: 要应用的函数
            iterable: 输入可迭代对象，每个元素是参数元组
            timeout: 超时时间（秒）

        返回:
            结果列表
        """
        def wrapper(args: Tuple[Any, ...]) -> R:
            return func(*args)

        return self.map(wrapper, iterable, timeout)

    def apply_chunked(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        array: np.ndarray,
        axis: int = 0
    ) -> np.ndarray:
        """
        对数组分块并行应用函数

        参数:
            func: 要应用的函数
            array: 输入数组
            axis: 分块轴

        返回:
            处理后的数组
        """
        chunks = self.distributor.split_array(array, axis)

        def process_chunk(item: Tuple[ChunkInfo, np.ndarray]) -> np.ndarray:
            _, chunk_data = item
            return func(chunk_data)

        results = self.map(process_chunk, chunks)

        return np.concatenate(results, axis=axis)

    def parallel_reduce(
        self,
        func: Callable[[T, T], T],
        iterable: Iterable[T],
        initial: Optional[T] = None
    ) -> T:
        """
        并行归约操作

        使用树形归约算法并行执行归约操作。

        参数:
            func: 二元归约函数
            iterable: 输入可迭代对象
            initial: 初始值

        返回:
            归约结果
        """
        items = list(iterable)

        if initial is not None:
            items.insert(0, initial)

        if not items:
            raise ValueError("无法对空序列进行归约")

        if len(items) == 1:
            return items[0]

        # 树形归约
        while len(items) > 1:
            pairs = [
                (items[i], items[i + 1])
                for i in range(0, len(items) - 1, 2)
            ]

            # 处理奇数个元素的情况
            if len(items) % 2 == 1:
                remaining = [items[-1]]
            else:
                remaining = []

            # 并行处理配对
            results = self.starmap(func, pairs)
            items = results + remaining

        return items[0]

    def parallel_for(
        self,
        func: Callable[[int], None],
        start: int,
        end: int,
        step: int = 1
    ) -> None:
        """
        并行for循环

        参数:
            func: 循环体函数，接受索引参数
            start: 起始索引
            end: 结束索引
            step: 步长
        """
        indices = range(start, end, step)
        self.map(func, indices)


# =============================================================================
# Numba加速函数
# =============================================================================

if NUMBA_AVAILABLE:
    @jit(nopython=True, parallel=True, cache=True)
    def parallel_sum(array: np.ndarray) -> float:
        """
        并行求和（Numba加速）

        使用Numba的parallel=True实现并行求和。

        参数:
            array: 输入数组

        返回:
            数组元素之和
        """
        total = 0.0
        for i in prange(len(array)):
            total += array[i]
        return total

    @jit(nopython=True, parallel=True, cache=True)
    def parallel_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        并行点积（Numba加速）

        参数:
            a: 第一个矩阵
            b: 第二个矩阵

        返回:
            点积结果
        """
        m, k = a.shape
        _, n = b.shape
        result = np.zeros((m, n), dtype=a.dtype)

        for i in prange(m):
            for j in range(n):
                total = 0.0
                for l in range(k):
                    total += a[i, l] * b[l, j]
                result[i, j] = total

        return result

    @jit(nopython=True, parallel=True, cache=True)
    def parallel_elementwise_multiply(
        a: np.ndarray,
        b: np.ndarray
    ) -> np.ndarray:
        """
        并行逐元素乘法（Numba加速）

        参数:
            a: 第一个数组
            b: 第二个数组

        返回:
            逐元素乘积
        """
        result = np.empty_like(a)
        for i in prange(len(a)):
            result[i] = a[i] * b[i]
        return result

    @jit(nopython=True, parallel=True, cache=True)
    def parallel_apply_function(
        array: np.ndarray,
        coefficients: np.ndarray
    ) -> np.ndarray:
        """
        并行应用多项式函数（Numba加速）

        计算 sum(coefficients[i] * x^i) 对于每个数组元素

        参数:
            array: 输入数组
            coefficients: 多项式系数

        返回:
            计算结果
        """
        result = np.zeros_like(array)
        n = len(coefficients)

        for i in prange(len(array)):
            x = array[i]
            power = 1.0
            total = 0.0
            for j in range(n):
                total += coefficients[j] * power
                power *= x
            result[i] = total

        return result

    @vectorize([float64(float64, float64)], target='parallel')
    def parallel_add(a: float, b: float) -> float:
        """
        并行加法（向量化）

        参数:
            a: 第一个操作数
            b: 第二个操作数

        返回:
            加法结果
        """
        return a + b

    @vectorize([float64(float64)], target='parallel')
    def parallel_sqrt(x: float) -> float:
        """
        并行平方根（向量化）

        参数:
            x: 输入值

        返回:
            平方根
        """
        return np.sqrt(x)

    @vectorize([float64(float64)], target='parallel')
    def parallel_exp(x: float) -> float:
        """
        并行指数函数（向量化）

        参数:
            x: 输入值

        返回:
            e^x
        """
        return np.exp(x)

else:
    # Numba不可用时的替代实现
    def parallel_sum(array: np.ndarray) -> float:
        """并行求和（NumPy回退）"""
        return float(np.sum(array))

    def parallel_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """并行点积（NumPy回退）"""
        return np.dot(a, b)

    def parallel_elementwise_multiply(
        a: np.ndarray,
        b: np.ndarray
    ) -> np.ndarray:
        """并行逐元素乘法（NumPy回退）"""
        return a * b

    def parallel_apply_function(
        array: np.ndarray,
        coefficients: np.ndarray
    ) -> np.ndarray:
        """并行应用多项式函数（NumPy回退）"""
        return np.polyval(coefficients[::-1], array)

    def parallel_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """并行加法（NumPy回退）"""
        return a + b

    def parallel_sqrt(x: np.ndarray) -> np.ndarray:
        """并行平方根（NumPy回退）"""
        return np.sqrt(x)

    def parallel_exp(x: np.ndarray) -> np.ndarray:
        """并行指数函数（NumPy回退）"""
        return np.exp(x)


# 创建全局并行执行器实例
_global_executor: Optional[ParallelExecutor] = None


def get_parallel_executor() -> ParallelExecutor:
    """
    获取全局并行执行器实例

    返回:
        ParallelExecutor实例
    """
    global _global_executor
    if _global_executor is None:
        _global_executor = ParallelExecutor()
    return _global_executor
