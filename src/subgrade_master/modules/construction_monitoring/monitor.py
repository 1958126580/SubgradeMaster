"""
施工监测主模块
==============

本模块提供施工监测的主控制器，整合数据采集、趋势分析和预警功能。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple, Any
from enum import Enum
import threading
import queue
import numpy as np
from loguru import logger

from subgrade_master.modules.construction_monitoring.models import (
    MonitoringPoint,
    MeasurementData,
    MonitoringSession,
    MonitoringType,
    TrendResult,
    AlertLevel,
    AlertInfo,
    MonitoringSummary,
)
from subgrade_master.modules.construction_monitoring.collector import DataCollector
from subgrade_master.modules.construction_monitoring.analyzer import TrendAnalyzer


class MonitoringState(Enum):
    """监测状态枚举"""
    IDLE = "idle"           # 空闲
    RUNNING = "running"     # 运行中
    PAUSED = "paused"       # 暂停
    STOPPED = "stopped"     # 已停止


@dataclass
class MonitoringConfig:
    """
    监测配置

    属性:
        auto_analyze: 是否自动分析
        analyze_interval: 分析间隔（秒）
        alert_callback: 预警回调函数
        stability_threshold: 稳定性阈值 (mm/d)
        anomaly_sigma: 异常检测标准差倍数
        min_data_points: 最小数据点数（用于分析）
    """
    auto_analyze: bool = True
    analyze_interval: float = 3600.0  # 1小时
    alert_callback: Optional[Callable[[AlertInfo], None]] = None
    stability_threshold: float = 0.5
    anomaly_sigma: float = 3.0
    min_data_points: int = 5


@dataclass
class PointStatus:
    """
    监测点状态

    属性:
        point_id: 监测点编号
        last_update: 最后更新时间
        current_value: 当前值
        cumulative: 累计变形
        rate: 变化速率
        is_stable: 是否稳定
        alert_level: 预警等级
        trend: 趋势分析结果
    """
    point_id: str
    last_update: Optional[datetime] = None
    current_value: float = 0.0
    cumulative: float = 0.0
    rate: float = 0.0
    is_stable: bool = False
    alert_level: Optional[AlertLevel] = None
    trend: Optional[TrendResult] = None


class ConstructionMonitor:
    """
    施工监测控制器

    整合数据采集、趋势分析和预警功能，提供统一的监测接口。

    属性:
        collector: 数据采集器
        analyzer: 趋势分析器
        config: 监测配置
        state: 监测状态

    方法:
        start: 启动监测
        stop: 停止监测
        pause: 暂停监测
        resume: 恢复监测
        add_point: 添加监测点
        record_data: 记录数据
        analyze_all: 分析所有监测点
        get_status: 获取监测点状态
        generate_report: 生成监测报告
    """

    def __init__(self, config: Optional[MonitoringConfig] = None):
        """
        初始化施工监测控制器

        参数:
            config: 监测配置
        """
        self.config = config or MonitoringConfig()

        self.collector = DataCollector()
        self.analyzer = TrendAnalyzer(
            stability_threshold=self.config.stability_threshold,
            anomaly_sigma=self.config.anomaly_sigma
        )

        self.state = MonitoringState.IDLE
        self._point_status: Dict[str, PointStatus] = {}
        self._alerts: List[AlertInfo] = []
        self._alert_queue: queue.Queue = queue.Queue()

        # 分析线程
        self._analyze_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # 事件监听器
        self._listeners: Dict[str, List[Callable]] = {
            "data_recorded": [],
            "alert_triggered": [],
            "analysis_completed": [],
        }

        logger.info("施工监测控制器已初始化")

    def add_listener(self, event: str, callback: Callable) -> None:
        """
        添加事件监听器

        参数:
            event: 事件名称
            callback: 回调函数
        """
        if event in self._listeners:
            self._listeners[event].append(callback)

    def _emit(self, event: str, *args, **kwargs) -> None:
        """触发事件"""
        if event in self._listeners:
            for callback in self._listeners[event]:
                try:
                    callback(*args, **kwargs)
                except Exception as e:
                    logger.error(f"事件回调执行失败: {e}")

    def start(self) -> None:
        """启动监测"""
        if self.state == MonitoringState.RUNNING:
            logger.warning("监测已在运行中")
            return

        self.state = MonitoringState.RUNNING
        self._stop_event.clear()

        if self.config.auto_analyze:
            self._analyze_thread = threading.Thread(
                target=self._auto_analyze_loop,
                daemon=True
            )
            self._analyze_thread.start()

        logger.info("施工监测已启动")

    def stop(self) -> None:
        """停止监测"""
        self.state = MonitoringState.STOPPED
        self._stop_event.set()

        if self._analyze_thread and self._analyze_thread.is_alive():
            self._analyze_thread.join(timeout=5)

        logger.info("施工监测已停止")

    def pause(self) -> None:
        """暂停监测"""
        if self.state == MonitoringState.RUNNING:
            self.state = MonitoringState.PAUSED
            logger.info("施工监测已暂停")

    def resume(self) -> None:
        """恢复监测"""
        if self.state == MonitoringState.PAUSED:
            self.state = MonitoringState.RUNNING
            logger.info("施工监测已恢复")

    def add_point(self, point: MonitoringPoint) -> None:
        """
        添加监测点

        参数:
            point: 监测点对象
        """
        self.collector.register_point(point)
        self._point_status[point.point_id] = PointStatus(point_id=point.point_id)

        logger.debug(f"监测点已添加: {point.point_id}")

    def add_points(self, points: List[MonitoringPoint]) -> None:
        """
        批量添加监测点

        参数:
            points: 监测点列表
        """
        for point in points:
            self.add_point(point)

    def record_data(
        self,
        point_id: str,
        value: float,
        timestamp: Optional[datetime] = None,
        operator: Optional[str] = None,
        notes: str = ""
    ) -> MeasurementData:
        """
        记录监测数据

        参数:
            point_id: 监测点编号
            value: 测量值
            timestamp: 时间戳
            operator: 操作人员
            notes: 备注

        返回:
            MeasurementData: 测量数据对象
        """
        data = self.collector.collect_manual(
            point_id=point_id,
            value=value,
            timestamp=timestamp,
            operator=operator,
            notes=notes
        )

        # 更新点状态
        self._update_point_status(point_id, data)

        # 触发事件
        self._emit("data_recorded", data)

        # 检查预警
        self._check_and_emit_alert(point_id)

        return data

    def record_batch(
        self,
        data_dict: Dict[str, float],
        timestamp: Optional[datetime] = None,
        session_id: Optional[str] = None
    ) -> MonitoringSession:
        """
        批量记录数据

        参数:
            data_dict: 监测点编号到测量值的字典
            timestamp: 时间戳
            session_id: 期次编号

        返回:
            MonitoringSession: 监测期次
        """
        session = self.collector.collect_batch(
            data_dict=data_dict,
            timestamp=timestamp,
            session_id=session_id
        )

        # 更新所有点状态
        for point_id in data_dict:
            if point_id in self._point_status:
                latest = self.collector.get_latest_data(point_id)
                if latest:
                    self._update_point_status(point_id, latest)
                    self._check_and_emit_alert(point_id)

        return session

    def _update_point_status(
        self,
        point_id: str,
        data: MeasurementData
    ) -> None:
        """更新监测点状态"""
        if point_id not in self._point_status:
            return

        status = self._point_status[point_id]
        status.last_update = data.timestamp
        status.current_value = data.value
        status.cumulative = data.cumulative
        status.rate = data.rate or 0.0

    def _check_and_emit_alert(self, point_id: str) -> None:
        """检查并触发预警"""
        if point_id not in self.collector.points:
            return

        point = self.collector.points[point_id]
        status = self._point_status.get(point_id)

        if status is None:
            return

        alert = self.analyzer.check_alert(
            point=point,
            current_value=status.current_value,
            cumulative=status.cumulative,
            rate=status.rate
        )

        if alert:
            status.alert_level = alert.level
            self._alerts.append(alert)
            self._alert_queue.put(alert)

            # 触发预警事件
            self._emit("alert_triggered", alert)

            # 调用回调
            if self.config.alert_callback:
                try:
                    self.config.alert_callback(alert)
                except Exception as e:
                    logger.error(f"预警回调执行失败: {e}")

            logger.warning(f"触发预警: {alert.message}")

    def analyze_point(self, point_id: str) -> Optional[TrendResult]:
        """
        分析单个监测点

        参数:
            point_id: 监测点编号

        返回:
            TrendResult: 趋势分析结果
        """
        times, values = self.collector.get_time_series(point_id)

        if len(times) < self.config.min_data_points:
            return None

        trend = self.analyzer.analyze_trend(times, values, point_id)

        # 更新状态
        if point_id in self._point_status:
            self._point_status[point_id].trend = trend

            # 检查稳定性
            is_stable, rate = self.analyzer.check_stability(times, values)
            self._point_status[point_id].is_stable = is_stable
            self._point_status[point_id].rate = rate

        return trend

    def analyze_all(self) -> Dict[str, TrendResult]:
        """
        分析所有监测点

        返回:
            监测点编号到趋势结果的字典
        """
        results = {}

        for point_id in self.collector.points:
            trend = self.analyze_point(point_id)
            if trend:
                results[point_id] = trend

        # 触发分析完成事件
        self._emit("analysis_completed", results)

        logger.info(f"分析完成: 共{len(results)}个监测点")

        return results

    def _auto_analyze_loop(self) -> None:
        """自动分析循环"""
        while not self._stop_event.is_set():
            if self.state == MonitoringState.RUNNING:
                try:
                    self.analyze_all()
                except Exception as e:
                    logger.error(f"自动分析失败: {e}")

            # 等待下次分析
            self._stop_event.wait(self.config.analyze_interval)

    def get_status(self, point_id: str) -> Optional[PointStatus]:
        """
        获取监测点状态

        参数:
            point_id: 监测点编号

        返回:
            PointStatus: 监测点状态
        """
        return self._point_status.get(point_id)

    def get_all_status(self) -> Dict[str, PointStatus]:
        """
        获取所有监测点状态

        返回:
            所有监测点状态字典
        """
        return self._point_status.copy()

    def get_alerts(
        self,
        level: Optional[AlertLevel] = None,
        point_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> List[AlertInfo]:
        """
        获取预警信息

        参数:
            level: 预警等级筛选
            point_id: 监测点筛选
            start_time: 开始时间
            end_time: 结束时间

        返回:
            预警信息列表
        """
        alerts = self._alerts.copy()

        if level is not None:
            alerts = [a for a in alerts if a.level == level]

        if point_id is not None:
            alerts = [a for a in alerts if a.point_id == point_id]

        if start_time is not None:
            alerts = [a for a in alerts if a.timestamp >= start_time]

        if end_time is not None:
            alerts = [a for a in alerts if a.timestamp <= end_time]

        return alerts

    def get_pending_alerts(self) -> List[AlertInfo]:
        """
        获取待处理的预警

        返回:
            待处理预警列表
        """
        alerts = []
        while not self._alert_queue.empty():
            try:
                alerts.append(self._alert_queue.get_nowait())
            except queue.Empty:
                break
        return alerts

    def detect_anomalies(self, point_id: str) -> List[int]:
        """
        检测异常数据点

        参数:
            point_id: 监测点编号

        返回:
            异常点索引列表
        """
        times, values = self.collector.get_time_series(point_id)
        return self.analyzer.detect_anomaly(times, values)

    def forecast(
        self,
        point_id: str,
        days: float = 30
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        预测未来变形

        参数:
            point_id: 监测点编号
            days: 预测天数

        返回:
            (预测时间, 预测值, 置信区间)
        """
        times, values = self.collector.get_time_series(point_id)
        return self.analyzer.forecast(times, values, days)

    def generate_summary(self) -> MonitoringSummary:
        """
        生成监测摘要

        返回:
            MonitoringSummary: 监测摘要
        """
        total_points = len(self.collector.points)

        # 统计各状态数量
        stable_count = sum(
            1 for s in self._point_status.values() if s.is_stable
        )

        alert_counts = {level: 0 for level in AlertLevel}
        for status in self._point_status.values():
            if status.alert_level:
                alert_counts[status.alert_level] += 1

        # 活跃预警数量
        active_alerts = len([
            a for a in self._alerts
            if a.timestamp > datetime.now() - timedelta(days=1)
        ])

        # 计算平均变化速率
        rates = [s.rate for s in self._point_status.values() if s.rate != 0]
        avg_rate = np.mean(rates) if rates else 0.0
        max_rate = max(rates) if rates else 0.0

        return MonitoringSummary(
            total_points=total_points,
            active_points=len([s for s in self._point_status.values() if s.last_update]),
            stable_points=stable_count,
            warning_points=alert_counts.get(AlertLevel.WARNING, 0),
            alarm_points=alert_counts.get(AlertLevel.ALARM, 0),
            critical_points=alert_counts.get(AlertLevel.CRITICAL, 0),
            active_alerts=active_alerts,
            average_rate=avg_rate,
            max_rate=max_rate
        )

    def generate_report(
        self,
        point_ids: Optional[List[str]] = None,
        include_forecast: bool = True,
        forecast_days: float = 30
    ) -> Dict[str, Any]:
        """
        生成监测报告

        参数:
            point_ids: 监测点列表（None表示全部）
            include_forecast: 是否包含预测
            forecast_days: 预测天数

        返回:
            报告数据字典
        """
        if point_ids is None:
            point_ids = list(self.collector.points.keys())

        report = {
            "report_time": datetime.now().isoformat(),
            "summary": self._summary_to_dict(self.generate_summary()),
            "points": {},
            "alerts": [self._alert_to_dict(a) for a in self.get_alerts()],
        }

        for point_id in point_ids:
            point = self.collector.points.get(point_id)
            status = self._point_status.get(point_id)

            if point is None:
                continue

            point_report = {
                "point_id": point_id,
                "name": point.name,
                "type": point.monitoring_type.value,
                "location": {
                    "x": point.x,
                    "y": point.y,
                    "z": point.z,
                },
            }

            if status:
                point_report["status"] = {
                    "last_update": status.last_update.isoformat() if status.last_update else None,
                    "current_value": status.current_value,
                    "cumulative": status.cumulative,
                    "rate": status.rate,
                    "is_stable": status.is_stable,
                    "alert_level": status.alert_level.value if status.alert_level else None,
                }

                if status.trend:
                    point_report["trend"] = {
                        "slope": status.trend.slope,
                        "r_squared": status.trend.r_squared,
                        "predicted_final": status.trend.predicted_final,
                        "days_to_stable": status.trend.days_to_stable,
                        "trend_type": status.trend.trend_type,
                    }

            # 历史数据
            history = self.collector.get_point_history(point_id)
            point_report["history"] = [
                {
                    "timestamp": d.timestamp.isoformat(),
                    "value": d.value,
                    "cumulative": d.cumulative,
                    "rate": d.rate,
                }
                for d in history
            ]

            # 异常检测
            anomalies = self.detect_anomalies(point_id)
            point_report["anomalies"] = anomalies

            # 预测
            if include_forecast and len(history) >= 5:
                t_pred, v_pred, ci = self.forecast(point_id, forecast_days)
                point_report["forecast"] = {
                    "days": t_pred.tolist(),
                    "values": v_pred.tolist(),
                    "confidence_interval": ci.tolist(),
                }

            report["points"][point_id] = point_report

        return report

    def _summary_to_dict(self, summary: MonitoringSummary) -> Dict[str, Any]:
        """将摘要转换为字典"""
        return {
            "total_points": summary.total_points,
            "active_points": summary.active_points,
            "stable_points": summary.stable_points,
            "warning_points": summary.warning_points,
            "alarm_points": summary.alarm_points,
            "critical_points": summary.critical_points,
            "active_alerts": summary.active_alerts,
            "average_rate": summary.average_rate,
            "max_rate": summary.max_rate,
        }

    def _alert_to_dict(self, alert: AlertInfo) -> Dict[str, Any]:
        """将预警转换为字典"""
        return {
            "point_id": alert.point_id,
            "level": alert.level.value,
            "current_value": alert.current_value,
            "threshold": alert.threshold,
            "message": alert.message,
            "timestamp": alert.timestamp.isoformat(),
        }

    def export_data(
        self,
        point_ids: Optional[List[str]] = None,
        format: str = "dict"
    ) -> Any:
        """
        导出监测数据

        参数:
            point_ids: 监测点列表（None表示全部）
            format: 导出格式 ("dict", "csv", "json")

        返回:
            导出数据
        """
        data = self.collector.export_to_dict(point_ids)

        if format == "dict":
            return data
        elif format == "json":
            import json
            return json.dumps(data, ensure_ascii=False, indent=2)
        elif format == "csv":
            return self._to_csv(data)
        else:
            raise ValueError(f"不支持的格式: {format}")

    def _to_csv(self, data: Dict[str, List[Dict]]) -> str:
        """转换为CSV格式"""
        lines = ["point_id,timestamp,value,cumulative,rate"]

        for point_id, records in data.items():
            for record in records:
                line = f"{point_id},{record['timestamp']},{record['value']},{record['cumulative']},{record['rate'] or ''}"
                lines.append(line)

        return "\n".join(lines)


class RealTimeMonitor(ConstructionMonitor):
    """
    实时监测控制器

    扩展ConstructionMonitor，提供实时数据流处理能力。

    方法:
        start_stream: 启动数据流
        process_data: 处理实时数据
        get_latest_values: 获取最新值
    """

    def __init__(self, config: Optional[MonitoringConfig] = None):
        """初始化实时监测控制器"""
        super().__init__(config)

        self._data_buffer: Dict[str, List[Tuple[datetime, float]]] = {}
        self._buffer_size = 100
        self._stream_active = False

        logger.info("实时监测控制器已初始化")

    def start_stream(self) -> None:
        """启动数据流"""
        self._stream_active = True
        self.start()
        logger.info("实时数据流已启动")

    def stop_stream(self) -> None:
        """停止数据流"""
        self._stream_active = False
        self.stop()
        logger.info("实时数据流已停止")

    def process_data(
        self,
        point_id: str,
        value: float,
        timestamp: Optional[datetime] = None
    ) -> Optional[AlertInfo]:
        """
        处理实时数据

        参数:
            point_id: 监测点编号
            value: 测量值
            timestamp: 时间戳

        返回:
            如果触发预警则返回AlertInfo，否则None
        """
        if not self._stream_active:
            return None

        if timestamp is None:
            timestamp = datetime.now()

        # 添加到缓冲区
        if point_id not in self._data_buffer:
            self._data_buffer[point_id] = []

        self._data_buffer[point_id].append((timestamp, value))

        # 限制缓冲区大小
        if len(self._data_buffer[point_id]) > self._buffer_size:
            self._data_buffer[point_id] = self._data_buffer[point_id][-self._buffer_size:]

        # 记录数据
        data = self.record_data(point_id, value, timestamp)

        # 检查最新预警
        alerts = self.get_pending_alerts()
        return alerts[-1] if alerts else None

    def get_latest_values(self) -> Dict[str, Tuple[datetime, float]]:
        """
        获取所有监测点最新值

        返回:
            监测点编号到(时间戳, 值)的字典
        """
        result = {}
        for point_id, buffer in self._data_buffer.items():
            if buffer:
                result[point_id] = buffer[-1]
        return result

    def get_buffer(
        self,
        point_id: str,
        last_n: Optional[int] = None
    ) -> List[Tuple[datetime, float]]:
        """
        获取缓冲区数据

        参数:
            point_id: 监测点编号
            last_n: 获取最后n条数据

        返回:
            (时间戳, 值)列表
        """
        buffer = self._data_buffer.get(point_id, [])
        if last_n is not None:
            return buffer[-last_n:]
        return buffer.copy()

    def clear_buffer(self, point_id: Optional[str] = None) -> None:
        """
        清空缓冲区

        参数:
            point_id: 监测点编号（None表示全部）
        """
        if point_id is None:
            self._data_buffer.clear()
        elif point_id in self._data_buffer:
            self._data_buffer[point_id] = []
