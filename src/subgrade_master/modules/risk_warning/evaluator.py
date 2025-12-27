"""
风险评估模块
============

本模块提供风险评估和分析功能。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from loguru import logger

from subgrade_master.modules.risk_warning.models import (
    RiskLevel,
    RiskCategory,
    RiskIndicator,
    RiskFactor,
    RiskAssessment,
    RiskThresholdConfig,
    RiskMatrix,
    DEFAULT_THRESHOLDS,
)


@dataclass
class EvaluatorConfig:
    """
    评估器配置

    属性:
        use_weighted_score: 是否使用加权评分
        score_weights: 各类别权重
        safety_factor_margin: 安全系数裕度
        trend_weight: 趋势权重
    """
    use_weighted_score: bool = True
    score_weights: Dict[RiskCategory, float] = None
    safety_factor_margin: float = 0.1
    trend_weight: float = 0.3

    def __post_init__(self):
        if self.score_weights is None:
            self.score_weights = {
                RiskCategory.SETTLEMENT: 1.0,
                RiskCategory.STABILITY: 1.2,
                RiskCategory.DEFORMATION: 1.0,
                RiskCategory.GROUNDWATER: 0.8,
                RiskCategory.CONSTRUCTION: 0.9,
                RiskCategory.GEOLOGICAL: 1.1,
                RiskCategory.ENVIRONMENTAL: 0.7,
            }


class RiskEvaluator:
    """
    风险评估器

    提供综合风险评估和分析功能。

    属性:
        config: 评估器配置
        thresholds: 阈值配置
        risk_matrix: 风险矩阵
        custom_rules: 自定义评估规则

    方法:
        evaluate_indicator: 评估单个指标
        evaluate_factor: 评估风险因素
        comprehensive_assessment: 综合风险评估
        calculate_overall_score: 计算总体风险分数
        generate_recommendations: 生成建议措施
    """

    def __init__(
        self,
        config: Optional[EvaluatorConfig] = None,
        thresholds: Optional[Dict[str, RiskThresholdConfig]] = None
    ):
        """
        初始化风险评估器

        参数:
            config: 评估器配置
            thresholds: 阈值配置
        """
        self.config = config or EvaluatorConfig()
        self.thresholds = thresholds or DEFAULT_THRESHOLDS.copy()
        self.risk_matrix = RiskMatrix()
        self._custom_rules: List[Callable[[Dict], Optional[RiskFactor]]] = []

        logger.debug("风险评估器已初始化")

    def add_threshold(
        self,
        name: str,
        threshold: RiskThresholdConfig
    ) -> None:
        """
        添加阈值配置

        参数:
            name: 阈值名称
            threshold: 阈值配置
        """
        self.thresholds[name] = threshold

    def add_custom_rule(
        self,
        rule: Callable[[Dict], Optional[RiskFactor]]
    ) -> None:
        """
        添加自定义评估规则

        参数:
            rule: 评估规则函数，接收数据字典，返回RiskFactor或None
        """
        self._custom_rules.append(rule)

    def evaluate_indicator(
        self,
        threshold_name: str,
        current_value: float
    ) -> RiskIndicator:
        """
        评估单个指标

        参数:
            threshold_name: 阈值名称
            current_value: 当前值

        返回:
            RiskIndicator: 风险指标
        """
        if threshold_name not in self.thresholds:
            raise ValueError(f"未知的阈值配置: {threshold_name}")

        threshold = self.thresholds[threshold_name]
        return threshold.to_indicator(current_value)

    def evaluate_factor(
        self,
        factor_id: str,
        name: str,
        category: RiskCategory,
        current_value: float,
        threshold_name: Optional[str] = None,
        weight: float = 1.0
    ) -> RiskFactor:
        """
        评估风险因素

        参数:
            factor_id: 因素编号
            name: 因素名称
            category: 风险类别
            current_value: 当前值
            threshold_name: 阈值名称
            weight: 权重

        返回:
            RiskFactor: 风险因素
        """
        if threshold_name and threshold_name in self.thresholds:
            indicator = self.evaluate_indicator(threshold_name, current_value)
            score = self._calculate_score(indicator)
        else:
            # 默认线性评分
            score = min(100.0, abs(current_value))

        return RiskFactor(
            factor_id=factor_id,
            name=name,
            category=category,
            weight=weight,
            score=score
        )

    def _calculate_score(self, indicator: RiskIndicator) -> float:
        """
        根据指标计算风险分数

        参数:
            indicator: 风险指标

        返回:
            风险分数 (0-100)
        """
        level = indicator.get_level()
        utilization = indicator.get_utilization()

        # 基础分数映射
        level_base_scores = {
            RiskLevel.SAFE: 0,
            RiskLevel.ATTENTION: 30,
            RiskLevel.WARNING: 50,
            RiskLevel.ALARM: 70,
            RiskLevel.CRITICAL: 90,
        }

        base = level_base_scores.get(level, 0)

        # 根据利用率调整
        if level == RiskLevel.SAFE:
            # 安全范围内，根据利用率线性增加
            return min(30, utilization * 0.3)
        elif level == RiskLevel.CRITICAL:
            # 危急状态，接近或超过100分
            return min(100, 90 + (utilization - 100) * 0.5)
        else:
            # 其他状态，在区间内插值
            return base + min(20, utilization * 0.2)

    def evaluate_settlement_risk(
        self,
        cumulative: float,
        rate: float,
        predicted_final: Optional[float] = None,
        days_to_stable: Optional[float] = None
    ) -> List[RiskFactor]:
        """
        评估沉降风险

        参数:
            cumulative: 累计沉降 (mm)
            rate: 沉降速率 (mm/d)
            predicted_final: 预测最终沉降 (mm)
            days_to_stable: 预测稳定时间 (days)

        返回:
            风险因素列表
        """
        factors = []

        # 累计沉降因素
        factors.append(self.evaluate_factor(
            factor_id="settlement_cumulative",
            name="累计沉降",
            category=RiskCategory.SETTLEMENT,
            current_value=cumulative,
            threshold_name="settlement_cumulative",
            weight=1.0
        ))

        # 沉降速率因素
        factors.append(self.evaluate_factor(
            factor_id="settlement_rate",
            name="沉降速率",
            category=RiskCategory.SETTLEMENT,
            current_value=rate,
            threshold_name="settlement_rate",
            weight=0.8
        ))

        # 预测最终沉降因素
        if predicted_final is not None:
            threshold = self.thresholds.get("settlement_cumulative")
            if threshold:
                # 评估预测值相对于阈值的风险
                score = 0.0
                if abs(predicted_final) >= threshold.critical:
                    score = 90
                elif abs(predicted_final) >= threshold.alarm:
                    score = 70
                elif abs(predicted_final) >= threshold.warning:
                    score = 50
                elif abs(predicted_final) >= threshold.attention:
                    score = 30

                factors.append(RiskFactor(
                    factor_id="settlement_predicted",
                    name="预测最终沉降",
                    category=RiskCategory.SETTLEMENT,
                    weight=0.6,
                    score=score,
                    description=f"预测最终沉降: {predicted_final:.1f}mm"
                ))

        return factors

    def evaluate_stability_risk(
        self,
        safety_factor: float,
        bearing_utilization: float,
        slope_angle: Optional[float] = None
    ) -> List[RiskFactor]:
        """
        评估稳定性风险

        参数:
            safety_factor: 安全系数
            bearing_utilization: 承载力利用率 (%)
            slope_angle: 边坡角度 (度)

        返回:
            风险因素列表
        """
        factors = []

        # 安全系数因素（注意：安全系数是越大越安全）
        sf_threshold = self.thresholds.get("slope_safety_factor")
        if sf_threshold:
            if safety_factor <= sf_threshold.critical:
                sf_score = 95
            elif safety_factor <= sf_threshold.alarm:
                sf_score = 75
            elif safety_factor <= sf_threshold.warning:
                sf_score = 55
            elif safety_factor <= sf_threshold.attention:
                sf_score = 35
            else:
                sf_score = 10

            factors.append(RiskFactor(
                factor_id="stability_safety_factor",
                name="安全系数",
                category=RiskCategory.STABILITY,
                weight=1.2,
                score=sf_score,
                description=f"当前安全系数: {safety_factor:.2f}"
            ))

        # 承载力利用率因素
        factors.append(self.evaluate_factor(
            factor_id="bearing_utilization",
            name="承载力利用率",
            category=RiskCategory.STABILITY,
            current_value=bearing_utilization,
            threshold_name="bearing_utilization",
            weight=1.0
        ))

        # 边坡角度因素
        if slope_angle is not None:
            # 简化的边坡风险评估
            if slope_angle > 45:
                slope_score = 80
            elif slope_angle > 35:
                slope_score = 60
            elif slope_angle > 25:
                slope_score = 40
            else:
                slope_score = 20

            factors.append(RiskFactor(
                factor_id="slope_angle",
                name="边坡角度",
                category=RiskCategory.STABILITY,
                weight=0.8,
                score=slope_score,
                description=f"边坡角度: {slope_angle:.1f}°"
            ))

        return factors

    def evaluate_groundwater_risk(
        self,
        pore_pressure: float,
        water_level_change: Optional[float] = None,
        seepage_rate: Optional[float] = None
    ) -> List[RiskFactor]:
        """
        评估地下水风险

        参数:
            pore_pressure: 孔隙水压力 (kPa)
            water_level_change: 水位变化 (m)
            seepage_rate: 渗流速度 (m/d)

        返回:
            风险因素列表
        """
        factors = []

        # 孔隙水压力因素
        factors.append(self.evaluate_factor(
            factor_id="pore_pressure",
            name="孔隙水压力",
            category=RiskCategory.GROUNDWATER,
            current_value=pore_pressure,
            threshold_name="pore_pressure",
            weight=1.0
        ))

        # 水位变化因素
        if water_level_change is not None:
            if abs(water_level_change) > 2.0:
                wl_score = 70
            elif abs(water_level_change) > 1.0:
                wl_score = 50
            elif abs(water_level_change) > 0.5:
                wl_score = 30
            else:
                wl_score = 10

            factors.append(RiskFactor(
                factor_id="water_level_change",
                name="水位变化",
                category=RiskCategory.GROUNDWATER,
                weight=0.8,
                score=wl_score,
                description=f"水位变化: {water_level_change:.2f}m"
            ))

        return factors

    def comprehensive_assessment(
        self,
        indicators: List[RiskIndicator],
        factors: List[RiskFactor],
        assessment_id: Optional[str] = None
    ) -> RiskAssessment:
        """
        综合风险评估

        参数:
            indicators: 风险指标列表
            factors: 风险因素列表
            assessment_id: 评估编号

        返回:
            RiskAssessment: 风险评估结果
        """
        if assessment_id is None:
            assessment_id = f"RA{datetime.now().strftime('%Y%m%d%H%M%S')}"

        # 计算总体分数
        overall_score = self.calculate_overall_score(factors)

        # 确定总体等级
        overall_level = self._score_to_level(overall_score)

        # 如果有指标直接触发高等级预警，则提升总体等级
        for indicator in indicators:
            ind_level = indicator.get_level()
            if self._level_priority(ind_level) > self._level_priority(overall_level):
                overall_level = ind_level

        # 生成建议
        recommendations = self.generate_recommendations(
            overall_level, indicators, factors
        )

        return RiskAssessment(
            assessment_id=assessment_id,
            timestamp=datetime.now(),
            overall_level=overall_level,
            overall_score=overall_score,
            indicators=indicators,
            factors=factors,
            recommendations=recommendations
        )

    def calculate_overall_score(self, factors: List[RiskFactor]) -> float:
        """
        计算总体风险分数

        参数:
            factors: 风险因素列表

        返回:
            总体风险分数 (0-100)
        """
        if not factors:
            return 0.0

        if self.config.use_weighted_score:
            # 加权平均
            total_weight = 0.0
            weighted_sum = 0.0

            for factor in factors:
                category_weight = self.config.score_weights.get(factor.category, 1.0)
                effective_weight = factor.weight * category_weight
                weighted_sum += factor.score * effective_weight
                total_weight += effective_weight

            if total_weight > 0:
                return weighted_sum / total_weight
            return 0.0
        else:
            # 简单平均
            return np.mean([f.score for f in factors])

    def _score_to_level(self, score: float) -> RiskLevel:
        """分数转换为等级"""
        if score >= 85:
            return RiskLevel.CRITICAL
        elif score >= 65:
            return RiskLevel.ALARM
        elif score >= 45:
            return RiskLevel.WARNING
        elif score >= 25:
            return RiskLevel.ATTENTION
        else:
            return RiskLevel.SAFE

    def _level_priority(self, level: RiskLevel) -> int:
        """等级优先级"""
        priorities = {
            RiskLevel.SAFE: 0,
            RiskLevel.ATTENTION: 1,
            RiskLevel.WARNING: 2,
            RiskLevel.ALARM: 3,
            RiskLevel.CRITICAL: 4,
        }
        return priorities.get(level, 0)

    def generate_recommendations(
        self,
        level: RiskLevel,
        indicators: List[RiskIndicator],
        factors: List[RiskFactor]
    ) -> List[str]:
        """
        生成建议措施

        参数:
            level: 风险等级
            indicators: 风险指标列表
            factors: 风险因素列表

        返回:
            建议措施列表
        """
        recommendations = []

        # 根据总体等级给出通用建议
        if level == RiskLevel.CRITICAL:
            recommendations.append("立即停止施工，组织专家会商")
            recommendations.append("启动应急预案，疏散可能受影响区域人员")
            recommendations.append("加强监测频率至每小时一次")
        elif level == RiskLevel.ALARM:
            recommendations.append("暂停相关区域施工作业")
            recommendations.append("通知项目负责人和监理单位")
            recommendations.append("加强监测频率至每2小时一次")
        elif level == RiskLevel.WARNING:
            recommendations.append("加强监测，密切关注发展趋势")
            recommendations.append("准备应急措施")
            recommendations.append("监测频率调整为每4小时一次")
        elif level == RiskLevel.ATTENTION:
            recommendations.append("保持正常监测")
            recommendations.append("关注变化趋势")

        # 根据具体因素给出针对性建议
        for factor in factors:
            if factor.score >= 70:
                if factor.category == RiskCategory.SETTLEMENT:
                    if "速率" in factor.name:
                        recommendations.append("控制施工荷载增加速度")
                        recommendations.append("考虑采用堆载预压或排水固结措施")
                    else:
                        recommendations.append("验算路基稳定性和工后沉降")
                        recommendations.append("考虑地基处理措施")
                elif factor.category == RiskCategory.STABILITY:
                    if "安全系数" in factor.name:
                        recommendations.append("立即进行边坡稳定性复核")
                        recommendations.append("考虑设置支护结构或减载")
                    else:
                        recommendations.append("控制地基应力水平")
                        recommendations.append("考虑加固地基")
                elif factor.category == RiskCategory.GROUNDWATER:
                    recommendations.append("检查排水系统是否正常工作")
                    recommendations.append("监测地下水位变化")
                    recommendations.append("考虑增设排水措施")
                elif factor.category == RiskCategory.DEFORMATION:
                    recommendations.append("检查变形原因")
                    recommendations.append("必要时采取加固措施")

        # 去重
        return list(dict.fromkeys(recommendations))

    def evaluate_trend(
        self,
        values: List[float],
        times: Optional[List[float]] = None
    ) -> Tuple[str, float]:
        """
        评估变化趋势

        参数:
            values: 测量值序列
            times: 时间序列

        返回:
            (趋势描述, 趋势分数)
        """
        if len(values) < 3:
            return "数据不足", 0.0

        values = np.array(values)

        if times is None:
            times = np.arange(len(values))
        else:
            times = np.array(times)

        # 线性拟合
        coeffs = np.polyfit(times, values, 1)
        slope = coeffs[0]

        # 计算最近变化
        recent_change = values[-1] - values[-3] if len(values) >= 3 else 0

        # 判断趋势
        if abs(slope) < 0.01 and abs(recent_change) < 0.1:
            trend = "稳定"
            score = 10
        elif slope > 0 and recent_change > 0:
            if slope > 1.0:
                trend = "快速增加"
                score = 80
            else:
                trend = "缓慢增加"
                score = 40
        elif slope < 0 and recent_change < 0:
            if abs(slope) > 1.0:
                trend = "快速减小"
                score = 80
            else:
                trend = "缓慢减小"
                score = 40
        else:
            trend = "波动"
            score = 50

        return trend, score

    def apply_custom_rules(self, data: Dict) -> List[RiskFactor]:
        """
        应用自定义规则

        参数:
            data: 数据字典

        返回:
            风险因素列表
        """
        factors = []
        for rule in self._custom_rules:
            try:
                factor = rule(data)
                if factor is not None:
                    factors.append(factor)
            except Exception as e:
                logger.error(f"自定义规则执行失败: {e}")
        return factors
