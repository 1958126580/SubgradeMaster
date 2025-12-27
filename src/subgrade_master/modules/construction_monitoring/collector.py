"""
数据采集模块
============

本模块提供监测数据采集功能，支持多种数据源。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from loguru import logger

from subgrade_master.modules.construction_monitoring.models import (
    MonitoringPoint,
    MeasurementData,
    MonitoringSession,
    MonitoringType,
)


class DataCollector:
    """
    数据采集器

    负责从各种数据源采集监测数据。

    属性:
        points: 监测点字典
        sessions: 监测期次列表
        data_handlers: 数据处理器

    方法:
        register_point: 注册监测点
        collect_manual: 手动录入数据
        collect_batch: 批量采集数据
        get_point_history: 获取监测点历史数据
        export_data: 导出数据
    """

    def __init__(self):
        """初始化数据采集器"""
        self.points: Dict[str, MonitoringPoint] = {}
        self.sessions: List[MonitoringSession] = []
        self.data_history: Dict[str, List[MeasurementData]] = {}
        self._data_handlers: Dict[str, Callable] = {}

        logger.debug("数据采集器已初始化")

    def register_point(self, point: MonitoringPoint) -> None:
        """
        注册监测点

        参数:
            point: 监测点对象
        """
        self.points[point.point_id] = point
        if point.point_id not in self.data_history:
            self.data_history[point.point_id] = []

        logger.debug(f"监测点已注册: {point.point_id}")

    def register_handler(
        self,
        name: str,
        handler: Callable[[MonitoringPoint], float]
    ) -> None:
        """
        注册数据处理器

        参数:
            name: 处理器名称
            handler: 处理函数
        """
        self._data_handlers[name] = handler

    def collect_manual(
        self,
        point_id: str,
        value: float,
        timestamp: Optional[datetime] = None,
        operator: Optional[str] = None,
        notes: str = ""
    ) -> MeasurementData:
        """
        手动录入数据

        参数:
            point_id: 监测点编号
            value: 测量值
            timestamp: 时间戳
            operator: 操作人员
            notes: 备注

        返回:
            MeasurementData: 测量数据对象
        """
        if point_id not in self.points:
            raise ValueError(f"监测点 {point_id} 未注册")

        if timestamp is None:
            timestamp = datetime.now()

        # 计算累计值和变化速率
        cumulative = value
        rate = None

        history = self.data_history.get(point_id, [])
        if history:
            initial = history[0].value
            cumulative = value - initial

            # 计算变化速率 (mm/d)
            last = history[-1]
            dt = (timestamp - last.timestamp).total_seconds() / 86400
            if dt > 0:
                rate = (value - last.value) * 1000 / dt  # mm/d

        data = MeasurementData(
            point_id=point_id,
            timestamp=timestamp,
            value=value,
            cumulative=cumulative,
            rate=rate,
            operator=operator,
            notes=notes
        )

        self.data_history[point_id].append(data)

        logger.debug(f"数据已记录: {point_id} = {value}")

        return data

    def collect_batch(
        self,
        data_dict: Dict[str, float],
        timestamp: Optional[datetime] = None,
        session_id: Optional[str] = None
    ) -> MonitoringSession:
        """
        批量采集数据

        参数:
            data_dict: 监测点编号到测量值的字典
            timestamp: 时间戳
            session_id: 期次编号

        返回:
            MonitoringSession: 监测期次对象
        """
        if timestamp is None:
            timestamp = datetime.now()

        if session_id is None:
            session_id = f"S{timestamp.strftime('%Y%m%d%H%M%S')}"

        session = MonitoringSession(
            session_id=session_id,
            start_time=timestamp
        )

        for point_id, value in data_dict.items():
            if point_id in self.points:
                data = self.collect_manual(point_id, value, timestamp)
                session.add_measurement(data)

        session.end_time = datetime.now()
        self.sessions.append(session)

        logger.info(f"批量采集完成: 期次={session_id}, 点数={len(session.points)}")

        return session

    def get_point_history(
        self,
        point_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> List[MeasurementData]:
        """
        获取监测点历史数据

        参数:
            point_id: 监测点编号
            start_time: 开始时间
            end_time: 结束时间

        返回:
            测量数据列表
        """
        if point_id not in self.data_history:
            return []

        history = self.data_history[point_id]

        if start_time is not None:
            history = [d for d in history if d.timestamp >= start_time]

        if end_time is not None:
            history = [d for d in history if d.timestamp <= end_time]

        return sorted(history, key=lambda x: x.timestamp)

    def get_latest_data(self, point_id: str) -> Optional[MeasurementData]:
        """
        获取监测点最新数据

        参数:
            point_id: 监测点编号

        返回:
            最新测量数据
        """
        history = self.data_history.get(point_id, [])
        if not history:
            return None
        return history[-1]

    def get_time_series(
        self,
        point_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取时间序列数据

        参数:
            point_id: 监测点编号

        返回:
            (时间数组（天）, 值数组)
        """
        history = self.get_point_history(point_id)
        if not history:
            return np.array([]), np.array([])

        t0 = history[0].timestamp
        times = np.array([(d.timestamp - t0).total_seconds() / 86400 for d in history])
        values = np.array([d.value for d in history])

        return times, values

    def export_to_dict(
        self,
        point_ids: Optional[List[str]] = None
    ) -> Dict[str, List[Dict]]:
        """
        导出数据为字典格式

        参数:
            point_ids: 监测点编号列表（None表示全部）

        返回:
            导出数据字典
        """
        if point_ids is None:
            point_ids = list(self.points.keys())

        result = {}
        for point_id in point_ids:
            history = self.get_point_history(point_id)
            result[point_id] = [
                {
                    "timestamp": d.timestamp.isoformat(),
                    "value": d.value,
                    "cumulative": d.cumulative,
                    "rate": d.rate,
                }
                for d in history
            ]

        return result

    def clear_history(self, point_id: Optional[str] = None) -> None:
        """
        清除历史数据

        参数:
            point_id: 监测点编号（None表示清除全部）
        """
        if point_id is None:
            for pid in self.data_history:
                self.data_history[pid] = []
        elif point_id in self.data_history:
            self.data_history[point_id] = []
