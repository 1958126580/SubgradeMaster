"""
趋势分析模块
============

本模块提供监测数据趋势分析功能。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats, optimize
from loguru import logger

from subgrade_master.modules.construction_monitoring.models import (
    MonitoringPoint,
    MeasurementData,
    TrendResult,
    AlertLevel,
    AlertInfo,
)


class TrendAnalyzer:
    """
    趋势分析器

    提供监测数据趋势分析和预测功能。

    方法:
        analyze_trend: 分析趋势
        detect_anomaly: 检测异常
        predict_future: 预测未来值
        check_stability: 检查稳定性
    """

    def __init__(
        self,
        stability_threshold: float = 0.5,
        anomaly_sigma: float = 3.0
    ):
        """
        初始化趋势分析器

        参数:
            stability_threshold: 稳定性阈值 (mm/d)
            anomaly_sigma: 异常检测标准差倍数
        """
        self.stability_threshold = stability_threshold
        self.anomaly_sigma = anomaly_sigma

        logger.debug("趋势分析器已初始化")

    def analyze_trend(
        self,
        times: np.ndarray,
        values: np.ndarray,
        point_id: str = ""
    ) -> TrendResult:
        """
        分析数据趋势

        参数:
            times: 时间数组 (days)
            values: 测量值数组
            point_id: 监测点编号

        返回:
            TrendResult: 趋势分析结果
        """
        if len(times) < 3:
            return TrendResult(
                point_id=point_id,
                slope=0,
                intercept=values[-1] if len(values) > 0 else 0,
                r_squared=0,
                predicted_final=values[-1] if len(values) > 0 else 0,
                days_to_stable=0
            )

        # 线性拟合
        slope, intercept, r_value, p_value, std_err = stats.linregress(times, values)

        # 预测最终值（使用双曲线或指数衰减）
        predicted_final = self._predict_final(times, values)

        # 估算稳定时间
        days_to_stable = self._estimate_stability_time(times, values)

        # 确定趋势类型
        if abs(slope) < self.stability_threshold / 1000:  # 转换为m/d
            trend_type = "stable"
        elif slope > 0:
            trend_type = "increasing"
        else:
            trend_type = "decreasing"

        return TrendResult(
            point_id=point_id,
            slope=slope * 1000,  # 转换为mm/d
            intercept=intercept,
            r_squared=r_value ** 2,
            predicted_final=predicted_final,
            days_to_stable=days_to_stable,
            trend_type=trend_type
        )

    def _predict_final(self, times: np.ndarray, values: np.ndarray) -> float:
        """预测最终值（双曲线法）"""
        try:
            if len(times) < 5:
                return values[-1]

            # 双曲线拟合: t/s = a + b*t
            s = values - values[0]  # 相对沉降
            mask = np.abs(s) > 1e-10

            if np.sum(mask) < 3:
                return values[-1]

            t = times[mask]
            s_rel = s[mask]

            y = t / s_rel
            coeffs = np.polyfit(t, y, 1)
            b, a = coeffs

            if b > 0:
                s_final = 1 / b
                return values[0] + s_final
            else:
                return values[-1]

        except Exception:
            return values[-1]

    def _estimate_stability_time(
        self,
        times: np.ndarray,
        values: np.ndarray
    ) -> float:
        """估算稳定时间"""
        if len(times) < 5:
            return 365.0  # 默认1年

        # 计算变化速率
        dt = np.diff(times)
        dv = np.diff(values)
        rates = np.abs(dv / dt) * 1000  # mm/d

        # 拟合速率衰减
        if len(rates) < 3:
            return 365.0

        t_mid = (times[:-1] + times[1:]) / 2

        try:
            # 指数衰减拟合: rate = a * exp(-b*t)
            log_rates = np.log(rates + 1e-10)
            coeffs = np.polyfit(t_mid, log_rates, 1)
            b = -coeffs[0]

            if b > 0:
                # 达到稳定阈值的时间
                t_stable = np.log(rates[0] / self.stability_threshold) / b
                return max(0, t_stable)
            else:
                return 365.0

        except Exception:
            return 365.0

    def detect_anomaly(
        self,
        times: np.ndarray,
        values: np.ndarray
    ) -> List[int]:
        """
        检测异常数据点

        参数:
            times: 时间数组
            values: 测量值数组

        返回:
            异常点索引列表
        """
        if len(values) < 5:
            return []

        anomalies = []

        # 计算残差
        slope, intercept, _, _, _ = stats.linregress(times, values)
        predicted = intercept + slope * times
        residuals = values - predicted

        # 标准差
        std = np.std(residuals)

        # 检测超出3σ的点
        for i, r in enumerate(residuals):
            if abs(r) > self.anomaly_sigma * std:
                anomalies.append(i)

        return anomalies

    def check_stability(
        self,
        times: np.ndarray,
        values: np.ndarray,
        window_days: float = 30
    ) -> Tuple[bool, float]:
        """
        检查是否达到稳定

        参数:
            times: 时间数组 (days)
            values: 测量值数组
            window_days: 检查窗口 (days)

        返回:
            (是否稳定, 当前速率)
        """
        if len(times) < 3:
            return False, 0.0

        # 取最近窗口内的数据
        mask = times >= times[-1] - window_days
        t_window = times[mask]
        v_window = values[mask]

        if len(t_window) < 2:
            return False, 0.0

        # 计算平均速率
        slope, _, _, _, _ = stats.linregress(t_window, v_window)
        rate = abs(slope) * 1000  # mm/d

        is_stable = rate < self.stability_threshold

        return is_stable, rate

    def check_alert(
        self,
        point: MonitoringPoint,
        current_value: float,
        cumulative: float,
        rate: float
    ) -> Optional[AlertInfo]:
        """
        检查预警状态

        参数:
            point: 监测点
            current_value: 当前值
            cumulative: 累计值
            rate: 变化速率

        返回:
            AlertInfo如果触发预警，否则None
        """
        # 检查累计值阈值
        for level in [AlertLevel.CRITICAL, AlertLevel.ALARM, AlertLevel.WARNING, AlertLevel.ATTENTION]:
            threshold = point.get_threshold(level)
            if threshold is not None:
                if abs(cumulative) >= threshold:
                    return AlertInfo(
                        point_id=point.point_id,
                        level=level,
                        current_value=cumulative,
                        threshold=threshold,
                        message=f"{point.name}累计变形{cumulative*1000:.1f}mm超过{level.value}阈值{threshold*1000:.1f}mm"
                    )

        return None

    def forecast(
        self,
        times: np.ndarray,
        values: np.ndarray,
        forecast_days: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        预测未来值

        参数:
            times: 历史时间数组
            values: 历史值数组
            forecast_days: 预测天数

        返回:
            (预测时间, 预测值, 置信区间)
        """
        if len(times) < 5:
            t_pred = np.array([times[-1] + forecast_days])
            v_pred = np.array([values[-1]])
            ci = np.array([0.0])
            return t_pred, v_pred, ci

        # 生成预测时间点
        t_pred = np.linspace(times[-1], times[-1] + forecast_days, 20)

        # 使用双曲线预测
        try:
            s = values - values[0]
            mask = np.abs(s) > 1e-10
            t = times[mask]
            s_rel = s[mask]

            y = t / s_rel
            coeffs = np.polyfit(t, y, 1)
            b, a = coeffs

            v_pred = values[0] + t_pred / (a + b * t_pred)

            # 置信区间（简化估计）
            residuals = s_rel - t / (a + b * t)
            ci = 2 * np.std(residuals) * np.ones_like(t_pred)

        except Exception:
            # 回退到线性预测
            slope, intercept, _, _, std_err = stats.linregress(times, values)
            v_pred = intercept + slope * t_pred
            ci = 2 * std_err * np.ones_like(t_pred)

        return t_pred, v_pred, ci
