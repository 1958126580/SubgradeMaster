"""
施工监测模块测试
================

测试数据采集、趋势分析和预警功能。
"""

import pytest
import numpy as np
from datetime import datetime, timedelta

from subgrade_master.modules.construction_monitoring import (
    ConstructionMonitor,
    RealTimeMonitor,
    DataCollector,
    TrendAnalyzer,
    MonitoringPoint,
    MeasurementData,
    MonitoringType,
    AlertLevel,
    MonitoringConfig,
)


class TestDataCollector:
    """数据采集器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.collector = DataCollector()

    def test_register_point(self, sample_monitoring_points):
        """测试注册监测点"""
        for point_data in sample_monitoring_points:
            point = MonitoringPoint(
                point_id=point_data["point_id"],
                name=point_data["name"],
                monitoring_type=MonitoringType.SETTLEMENT,
                x=point_data["x"],
                y=point_data["y"],
                z=point_data["z"],
            )
            self.collector.register_point(point)

        assert len(self.collector.points) == 2
        assert "JC-01" in self.collector.points

    def test_collect_manual(self, sample_monitoring_points):
        """测试手动数据采集"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.collector.register_point(point)

        # 采集数据
        data = self.collector.collect_manual("JC-01", value=-0.005)

        assert data.point_id == "JC-01"
        assert data.value == -0.005
        assert data.timestamp is not None

    def test_collect_sequential(self):
        """测试连续数据采集"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.collector.register_point(point)

        # 采集多期数据
        base_time = datetime.now()
        values = [0, -0.003, -0.007, -0.012, -0.018]

        for i, value in enumerate(values):
            timestamp = base_time + timedelta(days=i)
            self.collector.collect_manual("JC-01", value, timestamp)

        history = self.collector.get_point_history("JC-01")

        assert len(history) == 5
        # 验证累计值计算
        assert history[-1].cumulative == pytest.approx(-0.018, abs=0.001)

    def test_get_time_series(self):
        """测试获取时间序列"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.collector.register_point(point)

        base_time = datetime.now()
        for i in range(10):
            timestamp = base_time + timedelta(days=i)
            value = -0.001 * i
            self.collector.collect_manual("JC-01", value, timestamp)

        times, values = self.collector.get_time_series("JC-01")

        assert len(times) == 10
        assert len(values) == 10
        assert times[0] == 0
        assert times[-1] == pytest.approx(9, abs=0.01)

    def test_collect_batch(self):
        """测试批量采集"""
        for i in range(3):
            point = MonitoringPoint(
                point_id=f"JC-0{i+1}",
                name=f"沉降监测点{i+1}",
                monitoring_type=MonitoringType.SETTLEMENT,
                x=100.0 + i*20, y=50.0, z=0.0,
            )
            self.collector.register_point(point)

        data_dict = {
            "JC-01": -0.005,
            "JC-02": -0.003,
            "JC-03": -0.008,
        }

        session = self.collector.collect_batch(data_dict)

        assert session is not None
        assert len(session.points) == 3


class TestTrendAnalyzer:
    """趋势分析器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.analyzer = TrendAnalyzer()

    def test_analyze_trend(self, sample_time_series):
        """测试趋势分析"""
        times = sample_time_series["times"]
        values = sample_time_series["values"]

        result = self.analyzer.analyze_trend(times, values, "JC-01")

        assert result.point_id == "JC-01"
        assert result.slope != 0
        assert 0 <= result.r_squared <= 1
        assert result.trend_type in ["stable", "increasing", "decreasing"]

    def test_detect_anomaly(self, sample_time_series):
        """测试异常检测"""
        times = sample_time_series["times"]
        values = sample_time_series["values"].copy()

        # 注入异常点
        values[25] = values[25] + 0.05  # 明显的异常值

        anomalies = self.analyzer.detect_anomaly(times, values)

        assert len(anomalies) > 0
        assert 25 in anomalies

    def test_check_stability(self, sample_time_series):
        """测试稳定性检查"""
        times = sample_time_series["times"]
        values = sample_time_series["values"]

        is_stable, rate = self.analyzer.check_stability(times, values)

        assert isinstance(is_stable, bool)
        assert rate >= 0

    def test_forecast(self, sample_time_series):
        """测试预测"""
        times = sample_time_series["times"]
        values = sample_time_series["values"]

        t_pred, v_pred, ci = self.analyzer.forecast(times, values, forecast_days=30)

        assert len(t_pred) == 20  # 默认20个预测点
        assert len(v_pred) == 20
        assert len(ci) == 20


class TestConstructionMonitor:
    """施工监测控制器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.monitor = ConstructionMonitor()

    def test_add_point(self, sample_monitoring_points):
        """测试添加监测点"""
        for point_data in sample_monitoring_points:
            point = MonitoringPoint(
                point_id=point_data["point_id"],
                name=point_data["name"],
                monitoring_type=MonitoringType.SETTLEMENT,
                x=point_data["x"],
                y=point_data["y"],
                z=point_data["z"],
            )
            self.monitor.add_point(point)

        status = self.monitor.get_all_status()
        assert len(status) == 2

    def test_record_data(self, sample_monitoring_points):
        """测试记录数据"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.monitor.add_point(point)

        data = self.monitor.record_data("JC-01", -0.005)

        assert data.value == -0.005

        status = self.monitor.get_status("JC-01")
        assert status.current_value == -0.005

    def test_analyze_point(self):
        """测试分析单个监测点"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.monitor.add_point(point)

        # 添加足够的数据
        base_time = datetime.now()
        for i in range(10):
            timestamp = base_time + timedelta(days=i)
            value = -0.001 * i
            self.monitor.record_data("JC-01", value, timestamp)

        trend = self.monitor.analyze_point("JC-01")

        assert trend is not None
        assert trend.point_id == "JC-01"

    def test_generate_summary(self):
        """测试生成摘要"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.monitor.add_point(point)
        self.monitor.record_data("JC-01", -0.005)

        summary = self.monitor.generate_summary()

        assert summary.total_points == 1
        assert summary.active_points >= 0

    def test_generate_report(self):
        """测试生成报告"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.monitor.add_point(point)

        for i in range(5):
            self.monitor.record_data("JC-01", -0.001 * i)

        report = self.monitor.generate_report()

        assert "report_time" in report
        assert "summary" in report
        assert "points" in report
        assert "JC-01" in report["points"]


class TestRealTimeMonitor:
    """实时监测控制器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.monitor = RealTimeMonitor()

    def test_process_data(self):
        """测试处理实时数据"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.monitor.add_point(point)
        self.monitor.start_stream()

        result = self.monitor.process_data("JC-01", -0.005)

        self.monitor.stop_stream()

        assert self.monitor.get_status("JC-01").current_value == -0.005

    def test_get_buffer(self):
        """测试获取缓冲区数据"""
        point = MonitoringPoint(
            point_id="JC-01",
            name="沉降监测点1",
            monitoring_type=MonitoringType.SETTLEMENT,
            x=100.0, y=50.0, z=0.0,
        )
        self.monitor.add_point(point)
        self.monitor.start_stream()

        for i in range(5):
            self.monitor.process_data("JC-01", -0.001 * i)

        buffer = self.monitor.get_buffer("JC-01")

        self.monitor.stop_stream()

        assert len(buffer) == 5

    def test_get_latest_values(self):
        """测试获取最新值"""
        for i in range(3):
            point = MonitoringPoint(
                point_id=f"JC-0{i+1}",
                name=f"沉降监测点{i+1}",
                monitoring_type=MonitoringType.SETTLEMENT,
                x=100.0 + i*20, y=50.0, z=0.0,
            )
            self.monitor.add_point(point)

        self.monitor.start_stream()

        self.monitor.process_data("JC-01", -0.005)
        self.monitor.process_data("JC-02", -0.003)
        self.monitor.process_data("JC-03", -0.008)

        latest = self.monitor.get_latest_values()

        self.monitor.stop_stream()

        assert len(latest) == 3
        assert latest["JC-01"][1] == -0.005
