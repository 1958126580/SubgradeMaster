"""
风险预警管理器
==============

本模块提供风险预警的主控制器，整合评估和通知功能。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple
import threading
import queue
import numpy as np
from loguru import logger

from subgrade_master.modules.risk_warning.models import (
    RiskLevel,
    RiskCategory,
    RiskIndicator,
    RiskFactor,
    RiskAssessment,
    RiskThresholdConfig,
    WarningEvent,
    NotificationConfig,
    NotificationType,
    DEFAULT_THRESHOLDS,
)
from subgrade_master.modules.risk_warning.evaluator import RiskEvaluator, EvaluatorConfig
from subgrade_master.modules.risk_warning.notification import NotificationManager


@dataclass
class WarningConfig:
    """
    预警配置

    属性:
        auto_evaluate: 是否自动评估
        evaluate_interval: 评估间隔（秒）
        enable_notification: 是否启用通知
        archive_days: 历史记录保留天数
        aggregate_similar: 是否聚合相似预警
        aggregate_window: 聚合窗口（秒）
    """
    auto_evaluate: bool = True
    evaluate_interval: float = 3600.0  # 1小时
    enable_notification: bool = True
    archive_days: int = 30
    aggregate_similar: bool = True
    aggregate_window: float = 300.0  # 5分钟


class RiskWarningManager:
    """
    风险预警管理器

    整合风险评估和预警通知，提供统一的预警管理接口。

    属性:
        evaluator: 风险评估器
        notifier: 通知管理器
        config: 预警配置
        events: 预警事件列表
        assessments: 评估结果列表

    方法:
        evaluate: 执行风险评估
        trigger_warning: 触发预警
        acknowledge: 确认预警
        resolve: 解决预警
        get_active_warnings: 获取活跃预警
        generate_report: 生成预警报告
    """

    def __init__(
        self,
        config: Optional[WarningConfig] = None,
        evaluator_config: Optional[EvaluatorConfig] = None
    ):
        """
        初始化风险预警管理器

        参数:
            config: 预警配置
            evaluator_config: 评估器配置
        """
        self.config = config or WarningConfig()
        self.evaluator = RiskEvaluator(config=evaluator_config)
        self.notifier = NotificationManager()

        self._events: List[WarningEvent] = []
        self._assessments: List[RiskAssessment] = []
        self._event_lock = threading.Lock()

        # 事件监听器
        self._listeners: Dict[str, List[Callable]] = {
            "warning_triggered": [],
            "warning_acknowledged": [],
            "warning_resolved": [],
            "assessment_completed": [],
        }

        # 自动评估线程
        self._auto_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # 数据源
        self._data_sources: Dict[str, Callable[[], Dict[str, float]]] = {}

        logger.info("风险预警管理器已初始化")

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

    def register_data_source(
        self,
        name: str,
        source: Callable[[], Dict[str, float]]
    ) -> None:
        """
        注册数据源

        参数:
            name: 数据源名称
            source: 数据获取函数
        """
        self._data_sources[name] = source
        logger.debug(f"数据源已注册: {name}")

    def start(self) -> None:
        """启动预警系统"""
        self._stop_event.clear()

        if self.config.auto_evaluate:
            self._auto_thread = threading.Thread(
                target=self._auto_evaluate_loop,
                daemon=True
            )
            self._auto_thread.start()

        if self.config.enable_notification:
            self.notifier.start_async_worker()

        logger.info("风险预警系统已启动")

    def stop(self) -> None:
        """停止预警系统"""
        self._stop_event.set()

        if self._auto_thread:
            self._auto_thread.join(timeout=5)

        self.notifier.stop_async_worker()

        logger.info("风险预警系统已停止")

    def _auto_evaluate_loop(self) -> None:
        """自动评估循环"""
        while not self._stop_event.is_set():
            try:
                self.evaluate_all_sources()
            except Exception as e:
                logger.error(f"自动评估失败: {e}")

            self._stop_event.wait(self.config.evaluate_interval)

    def evaluate_all_sources(self) -> Dict[str, RiskAssessment]:
        """
        评估所有数据源

        返回:
            数据源名称到评估结果的字典
        """
        results = {}

        for name, source in self._data_sources.items():
            try:
                data = source()
                assessment = self.evaluate(data, source_name=name)
                results[name] = assessment
            except Exception as e:
                logger.error(f"数据源 {name} 评估失败: {e}")

        return results

    def evaluate(
        self,
        data: Dict[str, float],
        source_name: str = "default"
    ) -> RiskAssessment:
        """
        执行风险评估

        参数:
            data: 监测数据字典
            source_name: 数据源名称

        返回:
            RiskAssessment: 风险评估结果
        """
        indicators = []
        factors = []

        # 评估沉降风险
        if "settlement_cumulative" in data or "settlement_rate" in data:
            settlement_factors = self.evaluator.evaluate_settlement_risk(
                cumulative=data.get("settlement_cumulative", 0),
                rate=data.get("settlement_rate", 0),
                predicted_final=data.get("settlement_predicted"),
                days_to_stable=data.get("days_to_stable")
            )
            factors.extend(settlement_factors)

            # 创建指标
            if "settlement_cumulative" in data:
                indicators.append(self.evaluator.evaluate_indicator(
                    "settlement_cumulative",
                    data["settlement_cumulative"]
                ))
            if "settlement_rate" in data:
                indicators.append(self.evaluator.evaluate_indicator(
                    "settlement_rate",
                    data["settlement_rate"]
                ))

        # 评估稳定性风险
        if "safety_factor" in data or "bearing_utilization" in data:
            stability_factors = self.evaluator.evaluate_stability_risk(
                safety_factor=data.get("safety_factor", 1.5),
                bearing_utilization=data.get("bearing_utilization", 0),
                slope_angle=data.get("slope_angle")
            )
            factors.extend(stability_factors)

        # 评估地下水风险
        if "pore_pressure" in data:
            groundwater_factors = self.evaluator.evaluate_groundwater_risk(
                pore_pressure=data.get("pore_pressure", 0),
                water_level_change=data.get("water_level_change"),
                seepage_rate=data.get("seepage_rate")
            )
            factors.extend(groundwater_factors)

            indicators.append(self.evaluator.evaluate_indicator(
                "pore_pressure",
                data["pore_pressure"]
            ))

        # 评估水平位移
        if "horizontal_displacement" in data:
            factors.append(self.evaluator.evaluate_factor(
                factor_id="horizontal_displacement",
                name="水平位移",
                category=RiskCategory.DEFORMATION,
                current_value=data["horizontal_displacement"],
                threshold_name="horizontal_displacement"
            ))
            indicators.append(self.evaluator.evaluate_indicator(
                "horizontal_displacement",
                data["horizontal_displacement"]
            ))

        # 评估深层位移
        if "deep_displacement" in data:
            factors.append(self.evaluator.evaluate_factor(
                factor_id="deep_displacement",
                name="深层位移",
                category=RiskCategory.DEFORMATION,
                current_value=data["deep_displacement"],
                threshold_name="deep_displacement"
            ))
            indicators.append(self.evaluator.evaluate_indicator(
                "deep_displacement",
                data["deep_displacement"]
            ))

        # 应用自定义规则
        custom_factors = self.evaluator.apply_custom_rules(data)
        factors.extend(custom_factors)

        # 综合评估
        assessment = self.evaluator.comprehensive_assessment(
            indicators=indicators,
            factors=factors
        )

        # 记录评估结果
        with self._event_lock:
            self._assessments.append(assessment)

        # 触发评估完成事件
        self._emit("assessment_completed", assessment)

        # 根据评估结果触发预警
        if assessment.overall_level in [RiskLevel.WARNING, RiskLevel.ALARM, RiskLevel.CRITICAL]:
            self._trigger_from_assessment(assessment, source_name)

        # 检查各指标是否触发预警
        for indicator in indicators:
            level = indicator.get_level()
            if level in [RiskLevel.WARNING, RiskLevel.ALARM, RiskLevel.CRITICAL]:
                self.trigger_warning(
                    level=level,
                    category=indicator.category,
                    source=f"{source_name}:{indicator.name}",
                    message=f"{indicator.name}={indicator.current_value:.2f}{indicator.unit}超过{level.value}阈值",
                    current_value=indicator.current_value,
                    threshold=getattr(indicator, f"threshold_{level.value}")
                )

        logger.info(f"风险评估完成: {source_name}, 等级={assessment.overall_level.value}")

        return assessment

    def _trigger_from_assessment(
        self,
        assessment: RiskAssessment,
        source_name: str
    ) -> None:
        """根据评估结果触发预警"""
        critical_factors = assessment.get_critical_factors(threshold=65)

        if critical_factors:
            factor_names = ", ".join([f.name for f in critical_factors[:3]])
            message = f"综合风险评估达到{assessment.overall_level.value}等级，关键因素: {factor_names}"
        else:
            message = f"综合风险评估达到{assessment.overall_level.value}等级"

        self.trigger_warning(
            level=assessment.overall_level,
            category=RiskCategory.CONSTRUCTION,  # 综合评估归类为施工风险
            source=source_name,
            message=message,
            current_value=assessment.overall_score,
            threshold=65.0  # 预警阈值
        )

    def trigger_warning(
        self,
        level: RiskLevel,
        category: RiskCategory,
        source: str,
        message: str,
        current_value: float = 0.0,
        threshold: float = 0.0
    ) -> WarningEvent:
        """
        触发预警

        参数:
            level: 风险等级
            category: 风险类别
            source: 来源
            message: 预警消息
            current_value: 当前值
            threshold: 触发阈值

        返回:
            WarningEvent: 预警事件
        """
        # 检查是否需要聚合
        if self.config.aggregate_similar:
            existing = self._find_similar_event(level, category, source)
            if existing:
                logger.debug(f"预警已聚合: {source}")
                return existing

        event_id = f"WE{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

        event = WarningEvent(
            event_id=event_id,
            timestamp=datetime.now(),
            level=level,
            category=category,
            source=source,
            message=message,
            current_value=current_value,
            threshold=threshold
        )

        with self._event_lock:
            self._events.append(event)

        # 触发事件
        self._emit("warning_triggered", event)

        # 发送通知
        if self.config.enable_notification:
            self.notifier.notify_async(event)

        logger.warning(f"预警已触发: [{level.value}] {message}")

        return event

    def _find_similar_event(
        self,
        level: RiskLevel,
        category: RiskCategory,
        source: str
    ) -> Optional[WarningEvent]:
        """查找相似的未解决预警"""
        cutoff = datetime.now() - timedelta(seconds=self.config.aggregate_window)

        with self._event_lock:
            for event in reversed(self._events):
                if event.timestamp < cutoff:
                    break
                if (event.level == level and
                    event.category == category and
                    event.source == source and
                    not event.resolved):
                    return event

        return None

    def acknowledge(self, event_id: str, user: str) -> bool:
        """
        确认预警

        参数:
            event_id: 事件编号
            user: 确认人

        返回:
            是否成功
        """
        with self._event_lock:
            for event in self._events:
                if event.event_id == event_id:
                    event.acknowledge(user)
                    self._emit("warning_acknowledged", event, user)
                    logger.info(f"预警已确认: {event_id} by {user}")
                    return True

        return False

    def resolve(self, event_id: str, notes: str = "") -> bool:
        """
        解决预警

        参数:
            event_id: 事件编号
            notes: 备注

        返回:
            是否成功
        """
        with self._event_lock:
            for event in self._events:
                if event.event_id == event_id:
                    event.resolve()
                    event.notes = notes
                    self._emit("warning_resolved", event)
                    logger.info(f"预警已解决: {event_id}")
                    return True

        return False

    def get_event(self, event_id: str) -> Optional[WarningEvent]:
        """
        获取预警事件

        参数:
            event_id: 事件编号

        返回:
            预警事件或None
        """
        with self._event_lock:
            for event in self._events:
                if event.event_id == event_id:
                    return event
        return None

    def get_active_warnings(
        self,
        level: Optional[RiskLevel] = None,
        category: Optional[RiskCategory] = None
    ) -> List[WarningEvent]:
        """
        获取活跃预警

        参数:
            level: 等级筛选
            category: 类别筛选

        返回:
            预警事件列表
        """
        with self._event_lock:
            events = [e for e in self._events if not e.resolved]

        if level:
            events = [e for e in events if e.level == level]

        if category:
            events = [e for e in events if e.category == category]

        return sorted(events, key=lambda x: x.timestamp, reverse=True)

    def get_warning_history(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        level: Optional[RiskLevel] = None,
        limit: int = 100
    ) -> List[WarningEvent]:
        """
        获取预警历史

        参数:
            start_time: 开始时间
            end_time: 结束时间
            level: 等级筛选
            limit: 返回数量限制

        返回:
            预警事件列表
        """
        with self._event_lock:
            events = self._events.copy()

        if start_time:
            events = [e for e in events if e.timestamp >= start_time]

        if end_time:
            events = [e for e in events if e.timestamp <= end_time]

        if level:
            events = [e for e in events if e.level == level]

        return sorted(events, key=lambda x: x.timestamp, reverse=True)[:limit]

    def get_latest_assessment(self) -> Optional[RiskAssessment]:
        """
        获取最新评估结果

        返回:
            最新评估结果或None
        """
        with self._event_lock:
            if self._assessments:
                return self._assessments[-1]
        return None

    def get_assessment_history(
        self,
        limit: int = 20
    ) -> List[RiskAssessment]:
        """
        获取评估历史

        参数:
            limit: 返回数量限制

        返回:
            评估结果列表
        """
        with self._event_lock:
            return self._assessments[-limit:]

    def get_statistics(
        self,
        days: int = 7
    ) -> Dict[str, Any]:
        """
        获取预警统计

        参数:
            days: 统计天数

        返回:
            统计数据字典
        """
        cutoff = datetime.now() - timedelta(days=days)

        with self._event_lock:
            events = [e for e in self._events if e.timestamp >= cutoff]

        # 按等级统计
        level_counts = {level: 0 for level in RiskLevel}
        for event in events:
            level_counts[event.level] += 1

        # 按类别统计
        category_counts = {cat: 0 for cat in RiskCategory}
        for event in events:
            category_counts[event.category] += 1

        # 响应时间统计
        response_times = []
        for event in events:
            if event.acknowledged_at:
                delta = (event.acknowledged_at - event.timestamp).total_seconds()
                response_times.append(delta)

        # 解决率
        resolved_count = len([e for e in events if e.resolved])
        resolve_rate = resolved_count / len(events) * 100 if events else 0

        return {
            "period_days": days,
            "total_events": len(events),
            "by_level": {level.value: count for level, count in level_counts.items()},
            "by_category": {cat.value: count for cat, count in category_counts.items()},
            "avg_response_time": np.mean(response_times) if response_times else 0,
            "max_response_time": max(response_times) if response_times else 0,
            "resolve_rate": resolve_rate,
            "active_count": len([e for e in events if not e.resolved]),
        }

    def generate_report(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        生成预警报告

        参数:
            start_time: 开始时间
            end_time: 结束时间

        返回:
            报告数据字典
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(days=7)

        events = self.get_warning_history(
            start_time=start_time,
            end_time=end_time,
            limit=1000
        )

        # 获取最新评估
        latest_assessment = self.get_latest_assessment()

        # 统计数据
        days = (end_time - start_time).days or 1
        statistics = self.get_statistics(days=days)

        report = {
            "report_time": datetime.now().isoformat(),
            "period": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
                "days": days
            },
            "statistics": statistics,
            "current_status": {
                "overall_level": latest_assessment.overall_level.value if latest_assessment else "unknown",
                "overall_score": latest_assessment.overall_score if latest_assessment else 0,
                "active_warnings": len(self.get_active_warnings()),
            },
            "critical_events": [
                self._event_to_dict(e)
                for e in events
                if e.level in [RiskLevel.ALARM, RiskLevel.CRITICAL]
            ][:20],
            "recommendations": latest_assessment.recommendations if latest_assessment else [],
        }

        return report

    def _event_to_dict(self, event: WarningEvent) -> Dict[str, Any]:
        """将事件转换为字典"""
        return {
            "event_id": event.event_id,
            "timestamp": event.timestamp.isoformat(),
            "level": event.level.value,
            "category": event.category.value,
            "source": event.source,
            "message": event.message,
            "current_value": event.current_value,
            "threshold": event.threshold,
            "acknowledged": event.acknowledged,
            "resolved": event.resolved,
        }

    def cleanup_old_events(self, days: Optional[int] = None) -> int:
        """
        清理旧的预警事件

        参数:
            days: 保留天数

        返回:
            清理数量
        """
        if days is None:
            days = self.config.archive_days

        cutoff = datetime.now() - timedelta(days=days)

        with self._event_lock:
            old_count = len(self._events)
            self._events = [e for e in self._events if e.timestamp >= cutoff]
            removed = old_count - len(self._events)

        if removed > 0:
            logger.info(f"已清理 {removed} 条旧预警记录")

        return removed

    def export_events(
        self,
        format: str = "dict",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Any:
        """
        导出预警事件

        参数:
            format: 导出格式 ("dict", "json", "csv")
            start_time: 开始时间
            end_time: 结束时间

        返回:
            导出数据
        """
        events = self.get_warning_history(
            start_time=start_time,
            end_time=end_time,
            limit=10000
        )

        data = [self._event_to_dict(e) for e in events]

        if format == "dict":
            return data
        elif format == "json":
            import json
            return json.dumps(data, ensure_ascii=False, indent=2)
        elif format == "csv":
            lines = ["event_id,timestamp,level,category,source,message,current_value,threshold,acknowledged,resolved"]
            for e in events:
                line = (
                    f"{e.event_id},{e.timestamp.isoformat()},{e.level.value},"
                    f"{e.category.value},{e.source},\"{e.message}\","
                    f"{e.current_value},{e.threshold},{e.acknowledged},{e.resolved}"
                )
                lines.append(line)
            return "\n".join(lines)
        else:
            raise ValueError(f"不支持的格式: {format}")
