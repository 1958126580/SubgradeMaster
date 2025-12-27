"""
风险预警模块测试
================

测试风险评估和预警通知功能。
"""

import pytest
from datetime import datetime, timedelta

from subgrade_master.modules.risk_warning import (
    RiskWarningManager,
    RiskEvaluator,
    NotificationManager,
    RiskLevel,
    RiskCategory,
    RiskIndicator,
    RiskFactor,
    RiskAssessment,
    WarningEvent,
    DEFAULT_THRESHOLDS,
    WarningConfig,
    EvaluatorConfig,
)


class TestRiskEvaluator:
    """风险评估器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.evaluator = RiskEvaluator()

    def test_evaluate_indicator(self):
        """测试评估单个指标"""
        indicator = self.evaluator.evaluate_indicator(
            "settlement_cumulative",
            current_value=35.0  # 35mm
        )

        assert indicator.name == "累计沉降"
        assert indicator.current_value == 35.0
        assert indicator.get_level() == RiskLevel.WARNING

    def test_indicator_safe_level(self):
        """测试安全等级指标"""
        indicator = self.evaluator.evaluate_indicator(
            "settlement_cumulative",
            current_value=15.0  # 15mm - 安全范围
        )

        assert indicator.get_level() == RiskLevel.SAFE

    def test_indicator_critical_level(self):
        """测试危急等级指标"""
        indicator = self.evaluator.evaluate_indicator(
            "settlement_cumulative",
            current_value=90.0  # 90mm - 超过危急阈值
        )

        assert indicator.get_level() == RiskLevel.CRITICAL

    def test_evaluate_settlement_risk(self):
        """测试沉降风险评估"""
        factors = self.evaluator.evaluate_settlement_risk(
            cumulative=40.0,  # 40mm
            rate=3.0,  # 3mm/d
            predicted_final=80.0
        )

        assert len(factors) >= 2  # 至少累计沉降和速率
        assert any(f.factor_id == "settlement_cumulative" for f in factors)
        assert any(f.factor_id == "settlement_rate" for f in factors)

    def test_evaluate_stability_risk(self):
        """测试稳定性风险评估"""
        factors = self.evaluator.evaluate_stability_risk(
            safety_factor=1.2,  # 偏低
            bearing_utilization=85.0  # 偏高
        )

        assert len(factors) >= 2
        # 安全系数低应该得分高
        sf_factor = next(f for f in factors if "safety" in f.factor_id)
        assert sf_factor.score > 50

    def test_evaluate_groundwater_risk(self):
        """测试地下水风险评估"""
        factors = self.evaluator.evaluate_groundwater_risk(
            pore_pressure=90.0,  # 偏高
            water_level_change=1.5
        )

        assert len(factors) >= 1

    def test_comprehensive_assessment(self):
        """测试综合评估"""
        indicators = [
            self.evaluator.evaluate_indicator("settlement_cumulative", 35.0),
            self.evaluator.evaluate_indicator("settlement_rate", 2.5),
        ]

        factors = self.evaluator.evaluate_settlement_risk(
            cumulative=35.0,
            rate=2.5
        )

        assessment = self.evaluator.comprehensive_assessment(
            indicators=indicators,
            factors=factors
        )

        assert assessment.overall_level in RiskLevel
        assert 0 <= assessment.overall_score <= 100
        assert len(assessment.recommendations) > 0

    def test_generate_recommendations(self):
        """测试建议生成"""
        indicators = [
            self.evaluator.evaluate_indicator("settlement_cumulative", 55.0),
        ]
        factors = self.evaluator.evaluate_settlement_risk(cumulative=55.0, rate=0.5)

        recommendations = self.evaluator.generate_recommendations(
            level=RiskLevel.ALARM,
            indicators=indicators,
            factors=factors
        )

        assert len(recommendations) > 0
        # 应该包含相关建议
        assert any("暂停" in r or "通知" in r for r in recommendations)

    def test_calculate_overall_score(self):
        """测试总体分数计算"""
        factors = [
            RiskFactor(factor_id="f1", name="Factor1", category=RiskCategory.SETTLEMENT, weight=1.0, score=60),
            RiskFactor(factor_id="f2", name="Factor2", category=RiskCategory.SETTLEMENT, weight=0.5, score=40),
        ]

        score = self.evaluator.calculate_overall_score(factors)

        # 加权平均
        expected = (60 * 1.0 + 40 * 0.5) / (1.0 + 0.5)
        assert score == pytest.approx(expected, abs=5)


class TestNotificationManager:
    """通知管理器测试"""

    def setup_method(self):
        """测试前初始化"""
        self.manager = NotificationManager()

    def test_notify_database(self):
        """测试数据库记录"""
        event = WarningEvent(
            event_id="WE001",
            timestamp=datetime.now(),
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        records = self.manager.notify(event)

        assert len(records) > 0
        assert records[0].success

    def test_configure_callback(self):
        """测试配置回调通知"""
        received_events = []

        def callback(event, message):
            received_events.append(event)

        self.manager.configure_callback(
            callback=callback,
            min_level=RiskLevel.WARNING
        )

        event = WarningEvent(
            event_id="WE002",
            timestamp=datetime.now(),
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        self.manager.notify(event)

        assert len(received_events) == 1

    def test_min_level_filter(self):
        """测试最低等级过滤"""
        received_events = []

        def callback(event, message):
            received_events.append(event)

        self.manager.configure_callback(
            callback=callback,
            min_level=RiskLevel.ALARM  # 只接收ALARM及以上
        )

        # 发送WARNING级别的事件
        event = WarningEvent(
            event_id="WE003",
            timestamp=datetime.now(),
            level=RiskLevel.WARNING,  # 低于ALARM
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        self.manager.notify(event)

        # 不应该触发回调
        assert len(received_events) == 0

    def test_get_history(self):
        """测试获取通知历史"""
        event = WarningEvent(
            event_id="WE004",
            timestamp=datetime.now(),
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        self.manager.notify(event)

        history = self.manager.get_history()

        assert len(history) > 0


class TestRiskWarningManager:
    """风险预警管理器测试"""

    def setup_method(self):
        """测试前初始化"""
        config = WarningConfig(
            auto_evaluate=False,  # 禁用自动评估
            enable_notification=True
        )
        self.manager = RiskWarningManager(config=config)

    def test_evaluate(self):
        """测试风险评估"""
        data = {
            "settlement_cumulative": 35.0,
            "settlement_rate": 2.0,
        }

        assessment = self.manager.evaluate(data)

        assert assessment.overall_level in RiskLevel
        assert assessment.overall_score >= 0

    def test_trigger_warning(self):
        """测试触发预警"""
        event = self.manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="累计沉降超过预警阈值",
            current_value=35.0,
            threshold=30.0
        )

        assert event.event_id is not None
        assert event.level == RiskLevel.WARNING

    def test_acknowledge_warning(self):
        """测试确认预警"""
        event = self.manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        result = self.manager.acknowledge(event.event_id, "张三")

        assert result
        assert event.acknowledged
        assert event.acknowledged_by == "张三"

    def test_resolve_warning(self):
        """测试解决预警"""
        event = self.manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        result = self.manager.resolve(event.event_id, "已采取措施")

        assert result
        assert event.resolved

    def test_get_active_warnings(self):
        """测试获取活跃预警"""
        # 触发几个预警
        for i in range(3):
            self.manager.trigger_warning(
                level=RiskLevel.WARNING,
                category=RiskCategory.SETTLEMENT,
                source=f"JC-0{i+1}",
                message=f"测试预警{i+1}"
            )

        active = self.manager.get_active_warnings()

        assert len(active) == 3

    def test_get_statistics(self):
        """测试获取统计信息"""
        # 触发不同等级的预警
        self.manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="预警"
        )
        self.manager.trigger_warning(
            level=RiskLevel.ALARM,
            category=RiskCategory.STABILITY,
            source="JC-02",
            message="警报"
        )

        stats = self.manager.get_statistics(days=1)

        assert stats["total_events"] == 2
        assert stats["by_level"]["warning"] == 1
        assert stats["by_level"]["alarm"] == 1

    def test_generate_report(self):
        """测试生成报告"""
        self.manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="测试预警"
        )

        report = self.manager.generate_report()

        assert "report_time" in report
        assert "statistics" in report
        assert "current_status" in report

    def test_aggregate_similar_warnings(self):
        """测试聚合相似预警"""
        config = WarningConfig(
            auto_evaluate=False,
            aggregate_similar=True,
            aggregate_window=300.0  # 5分钟
        )
        manager = RiskWarningManager(config=config)

        # 触发两个相同来源的预警
        event1 = manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="预警1"
        )
        event2 = manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="预警2"
        )

        # 应该被聚合为同一个事件
        assert event1.event_id == event2.event_id

    def test_cleanup_old_events(self):
        """测试清理旧事件"""
        # 创建旧事件（需要手动设置时间戳）
        event = self.manager.trigger_warning(
            level=RiskLevel.WARNING,
            category=RiskCategory.SETTLEMENT,
            source="JC-01",
            message="旧预警"
        )

        # 清理30天前的事件
        removed = self.manager.cleanup_old_events(days=30)

        # 新事件不应该被清理
        assert event in self.manager.get_warning_history()
