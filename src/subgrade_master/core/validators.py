"""
数据验证模块
============

本模块提供数据验证和校验功能，确保输入数据的有效性和合理性。
支持工程参数范围检查、物理约束验证、数据完整性检查等。

主要类:
    - DataValidator: 数据验证器主类
    - ParameterValidator: 参数验证器
    - GeotechnicalValidator: 岩土参数验证器

验证规则:
    - 物理参数必须在合理范围内
    - 土力学参数必须满足物理约束
    - 几何参数必须为正值
    - 数组维度必须匹配

使用示例:
    >>> from subgrade_master.core.validators import DataValidator
    >>> validator = DataValidator()
    >>> result = validator.validate_soil_parameters(params)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
import numpy as np
from loguru import logger

from subgrade_master.core.constants import SOIL_CONSTANTS, GRAVITY


class ValidationLevel(str, Enum):
    """
    验证级别枚举

    ERROR: 严重错误，必须修正
    WARNING: 警告，可能有问题
    INFO: 信息，供参考
    """
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationResult:
    """
    验证结果数据类

    属性:
        is_valid: 是否通过验证
        level: 验证级别
        field: 相关字段名
        message: 验证消息
        value: 当前值
        expected: 期望值或范围
    """
    is_valid: bool
    level: ValidationLevel
    field: str
    message: str
    value: Any = None
    expected: Any = None

    def __str__(self) -> str:
        """格式化输出验证结果"""
        status = "✓" if self.is_valid else "✗"
        return f"[{status}] {self.level.value.upper()}: {self.field} - {self.message}"


@dataclass
class ValidationReport:
    """
    验证报告数据类

    汇总多个验证结果，提供整体验证状态。

    属性:
        results: 验证结果列表
        errors: 错误数量
        warnings: 警告数量
    """
    results: List[ValidationResult]

    @property
    def is_valid(self) -> bool:
        """是否全部通过验证（无错误）"""
        return all(
            r.is_valid or r.level != ValidationLevel.ERROR
            for r in self.results
        )

    @property
    def errors(self) -> List[ValidationResult]:
        """获取所有错误"""
        return [r for r in self.results if r.level == ValidationLevel.ERROR and not r.is_valid]

    @property
    def warnings(self) -> List[ValidationResult]:
        """获取所有警告"""
        return [r for r in self.results if r.level == ValidationLevel.WARNING and not r.is_valid]

    def __str__(self) -> str:
        """格式化输出验证报告"""
        lines = [
            f"验证报告: {'通过' if self.is_valid else '失败'}",
            f"错误: {len(self.errors)}, 警告: {len(self.warnings)}",
            "-" * 40,
        ]
        for result in self.results:
            if not result.is_valid:
                lines.append(str(result))
        return "\n".join(lines)


class ParameterValidator:
    """
    参数验证器

    提供基本的参数验证功能，包括范围检查、类型检查等。

    方法:
        validate_range: 验证数值范围
        validate_positive: 验证正数
        validate_non_negative: 验证非负数
        validate_array_shape: 验证数组形状
        validate_type: 验证数据类型
    """

    @staticmethod
    def validate_range(
        value: float,
        field: str,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        level: ValidationLevel = ValidationLevel.ERROR
    ) -> ValidationResult:
        """
        验证数值范围

        参数:
            value: 待验证的值
            field: 字段名称
            min_value: 最小值（可选）
            max_value: 最大值（可选）
            level: 验证级别

        返回:
            ValidationResult: 验证结果
        """
        if min_value is not None and value < min_value:
            return ValidationResult(
                is_valid=False,
                level=level,
                field=field,
                message=f"值 {value} 小于最小值 {min_value}",
                value=value,
                expected=f">= {min_value}"
            )

        if max_value is not None and value > max_value:
            return ValidationResult(
                is_valid=False,
                level=level,
                field=field,
                message=f"值 {value} 大于最大值 {max_value}",
                value=value,
                expected=f"<= {max_value}"
            )

        return ValidationResult(
            is_valid=True,
            level=level,
            field=field,
            message="验证通过",
            value=value,
            expected=f"[{min_value}, {max_value}]"
        )

    @staticmethod
    def validate_positive(
        value: float,
        field: str,
        level: ValidationLevel = ValidationLevel.ERROR
    ) -> ValidationResult:
        """
        验证正数

        参数:
            value: 待验证的值
            field: 字段名称
            level: 验证级别

        返回:
            ValidationResult: 验证结果
        """
        if value <= 0:
            return ValidationResult(
                is_valid=False,
                level=level,
                field=field,
                message=f"值 {value} 必须为正数",
                value=value,
                expected="> 0"
            )

        return ValidationResult(
            is_valid=True,
            level=level,
            field=field,
            message="验证通过",
            value=value
        )

    @staticmethod
    def validate_non_negative(
        value: float,
        field: str,
        level: ValidationLevel = ValidationLevel.ERROR
    ) -> ValidationResult:
        """
        验证非负数

        参数:
            value: 待验证的值
            field: 字段名称
            level: 验证级别

        返回:
            ValidationResult: 验证结果
        """
        if value < 0:
            return ValidationResult(
                is_valid=False,
                level=level,
                field=field,
                message=f"值 {value} 不能为负数",
                value=value,
                expected=">= 0"
            )

        return ValidationResult(
            is_valid=True,
            level=level,
            field=field,
            message="验证通过",
            value=value
        )

    @staticmethod
    def validate_array_shape(
        array: np.ndarray,
        field: str,
        expected_shape: Optional[Tuple[int, ...]] = None,
        expected_ndim: Optional[int] = None,
        level: ValidationLevel = ValidationLevel.ERROR
    ) -> ValidationResult:
        """
        验证数组形状

        参数:
            array: 待验证的数组
            field: 字段名称
            expected_shape: 期望的形状（可选）
            expected_ndim: 期望的维度数（可选）
            level: 验证级别

        返回:
            ValidationResult: 验证结果
        """
        if expected_ndim is not None and array.ndim != expected_ndim:
            return ValidationResult(
                is_valid=False,
                level=level,
                field=field,
                message=f"数组维度 {array.ndim} 不等于期望维度 {expected_ndim}",
                value=array.shape,
                expected=f"ndim={expected_ndim}"
            )

        if expected_shape is not None and array.shape != expected_shape:
            return ValidationResult(
                is_valid=False,
                level=level,
                field=field,
                message=f"数组形状 {array.shape} 不等于期望形状 {expected_shape}",
                value=array.shape,
                expected=expected_shape
            )

        return ValidationResult(
            is_valid=True,
            level=level,
            field=field,
            message="验证通过",
            value=array.shape
        )

    @staticmethod
    def validate_finite(
        value: Union[float, np.ndarray],
        field: str,
        level: ValidationLevel = ValidationLevel.ERROR
    ) -> ValidationResult:
        """
        验证数值是有限的（非NaN和非Inf）

        参数:
            value: 待验证的值或数组
            field: 字段名称
            level: 验证级别

        返回:
            ValidationResult: 验证结果
        """
        if isinstance(value, np.ndarray):
            if not np.all(np.isfinite(value)):
                nan_count = np.sum(np.isnan(value))
                inf_count = np.sum(np.isinf(value))
                return ValidationResult(
                    is_valid=False,
                    level=level,
                    field=field,
                    message=f"数组包含无效值: {nan_count}个NaN, {inf_count}个Inf",
                    value=f"NaN: {nan_count}, Inf: {inf_count}",
                    expected="全部有限值"
                )
        else:
            if not np.isfinite(value):
                return ValidationResult(
                    is_valid=False,
                    level=level,
                    field=field,
                    message=f"值 {value} 不是有限数",
                    value=value,
                    expected="有限数"
                )

        return ValidationResult(
            is_valid=True,
            level=level,
            field=field,
            message="验证通过",
            value="全部有限"
        )


class GeotechnicalValidator:
    """
    岩土工程参数验证器

    专门用于验证土力学和岩土工程参数的合理性。

    方法:
        validate_soil_parameters: 验证土体参数
        validate_layer_thickness: 验证土层厚度
        validate_water_table: 验证地下水位
        validate_bearing_capacity: 验证承载力
    """

    def __init__(self):
        """初始化岩土参数验证器"""
        self.param_validator = ParameterValidator()

    def validate_soil_parameters(
        self,
        soil_type: str,
        unit_weight: float,
        cohesion: float,
        friction_angle: float,
        elastic_modulus: float,
        poisson_ratio: float,
        strict: bool = False
    ) -> ValidationReport:
        """
        验证土体参数

        根据土类型检查各参数是否在合理范围内。

        参数:
            soil_type: 土类型（sand/clay/silt/gravel/soft_soil）
            unit_weight: 重度 (kN/m³)
            cohesion: 粘聚力 (kPa)
            friction_angle: 内摩擦角 (°)
            elastic_modulus: 弹性模量 (MPa)
            poisson_ratio: 泊松比
            strict: 是否使用严格验证（超出范围为错误而非警告）

        返回:
            ValidationReport: 验证报告
        """
        results: List[ValidationResult] = []
        level = ValidationLevel.ERROR if strict else ValidationLevel.WARNING

        # 验证土类型
        if soil_type not in SOIL_CONSTANTS:
            results.append(ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                field="soil_type",
                message=f"未知的土类型: {soil_type}",
                value=soil_type,
                expected=list(SOIL_CONSTANTS.keys())
            ))
            return ValidationReport(results=results)

        soil_params = SOIL_CONSTANTS[soil_type]

        # 验证重度
        if "unit_weight" in soil_params:
            param = soil_params["unit_weight"]
            results.append(self.param_validator.validate_range(
                unit_weight,
                "unit_weight（重度）",
                param.min_value,
                param.max_value,
                level
            ))

        # 验证粘聚力
        if "cohesion" in soil_params:
            param = soil_params["cohesion"]
            results.append(self.param_validator.validate_range(
                cohesion,
                "cohesion（粘聚力）",
                param.min_value,
                param.max_value,
                level
            ))

        # 验证内摩擦角
        if "friction_angle" in soil_params:
            param = soil_params["friction_angle"]
            results.append(self.param_validator.validate_range(
                friction_angle,
                "friction_angle（内摩擦角）",
                param.min_value,
                param.max_value,
                level
            ))

        # 验证弹性模量
        if "elastic_modulus" in soil_params:
            param = soil_params["elastic_modulus"]
            results.append(self.param_validator.validate_range(
                elastic_modulus,
                "elastic_modulus（弹性模量）",
                param.min_value,
                param.max_value,
                level
            ))

        # 验证泊松比
        if "poisson_ratio" in soil_params:
            param = soil_params["poisson_ratio"]
            results.append(self.param_validator.validate_range(
                poisson_ratio,
                "poisson_ratio（泊松比）",
                param.min_value,
                param.max_value,
                level
            ))

        # 额外的物理约束验证
        # 泊松比必须在0到0.5之间
        results.append(self.param_validator.validate_range(
            poisson_ratio,
            "poisson_ratio（物理约束）",
            0.0,
            0.5,
            ValidationLevel.ERROR
        ))

        # 内摩擦角必须在0到90度之间
        results.append(self.param_validator.validate_range(
            friction_angle,
            "friction_angle（物理约束）",
            0.0,
            90.0,
            ValidationLevel.ERROR
        ))

        return ValidationReport(results=results)

    def validate_layer_profile(
        self,
        depths: List[float],
        thicknesses: List[float],
        field: str = "layer_profile"
    ) -> ValidationReport:
        """
        验证土层剖面

        检查土层厚度和深度的合理性。

        参数:
            depths: 各层顶面深度列表
            thicknesses: 各层厚度列表
            field: 字段名称

        返回:
            ValidationReport: 验证报告
        """
        results: List[ValidationResult] = []

        # 验证列表长度一致
        if len(depths) != len(thicknesses):
            results.append(ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                field=field,
                message="深度列表和厚度列表长度不一致",
                value=f"depths: {len(depths)}, thicknesses: {len(thicknesses)}",
                expected="长度相等"
            ))
            return ValidationReport(results=results)

        # 验证各层厚度为正
        for i, thickness in enumerate(thicknesses):
            if thickness <= 0:
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    field=f"{field}[{i}].thickness",
                    message=f"第{i+1}层厚度必须为正数",
                    value=thickness,
                    expected="> 0"
                ))

        # 验证深度递增
        for i in range(1, len(depths)):
            if depths[i] <= depths[i-1]:
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    field=f"{field}[{i}].depth",
                    message=f"第{i+1}层深度必须大于第{i}层",
                    value=depths[i],
                    expected=f"> {depths[i-1]}"
                ))

        # 验证深度与厚度的一致性
        cumulative_depth = 0.0
        for i, (depth, thickness) in enumerate(zip(depths, thicknesses)):
            if i > 0 and abs(depth - cumulative_depth) > 0.001:
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.WARNING,
                    field=f"{field}[{i}]",
                    message=f"第{i+1}层深度与累积厚度不一致",
                    value=f"depth: {depth}, cumulative: {cumulative_depth}",
                    expected="depth == cumulative_thickness"
                ))
            cumulative_depth += thickness

        if not results:
            results.append(ValidationResult(
                is_valid=True,
                level=ValidationLevel.INFO,
                field=field,
                message="土层剖面验证通过",
                value=f"{len(depths)}层"
            ))

        return ValidationReport(results=results)

    def validate_water_table(
        self,
        water_level: float,
        ground_level: float = 0.0,
        min_depth: float = 0.0,
        max_depth: float = 100.0
    ) -> ValidationResult:
        """
        验证地下水位

        参数:
            water_level: 地下水位深度（相对于地面）
            ground_level: 地面标高
            min_depth: 最小深度
            max_depth: 最大深度

        返回:
            ValidationResult: 验证结果
        """
        # 水位不能高于地面
        if water_level < 0:
            return ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                field="water_level",
                message="地下水位不能高于地面",
                value=water_level,
                expected=">= 0"
            )

        # 水位应在合理范围内
        if water_level > max_depth:
            return ValidationResult(
                is_valid=False,
                level=ValidationLevel.WARNING,
                field="water_level",
                message=f"地下水位 {water_level}m 超出常见范围",
                value=water_level,
                expected=f"<= {max_depth}"
            )

        return ValidationResult(
            is_valid=True,
            level=ValidationLevel.INFO,
            field="water_level",
            message="地下水位验证通过",
            value=water_level
        )

    def validate_bearing_capacity(
        self,
        bearing_capacity: float,
        applied_load: float,
        safety_factor: float = 2.0
    ) -> ValidationResult:
        """
        验证承载力安全性

        参数:
            bearing_capacity: 地基承载力 (kPa)
            applied_load: 施加荷载 (kPa)
            safety_factor: 安全系数

        返回:
            ValidationResult: 验证结果
        """
        allowable_capacity = bearing_capacity / safety_factor

        if applied_load > allowable_capacity:
            utilization = applied_load / allowable_capacity * 100
            return ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                field="bearing_capacity",
                message=f"荷载 {applied_load:.2f}kPa 超过允许承载力 {allowable_capacity:.2f}kPa (利用率: {utilization:.1f}%)",
                value=applied_load,
                expected=f"<= {allowable_capacity:.2f}"
            )

        utilization = applied_load / allowable_capacity * 100
        if utilization > 80:
            return ValidationResult(
                is_valid=True,
                level=ValidationLevel.WARNING,
                field="bearing_capacity",
                message=f"承载力利用率 {utilization:.1f}% 偏高",
                value=utilization,
                expected="<= 80%"
            )

        return ValidationResult(
            is_valid=True,
            level=ValidationLevel.INFO,
            field="bearing_capacity",
            message=f"承载力验证通过 (利用率: {utilization:.1f}%)",
            value=utilization
        )


class DataValidator:
    """
    数据验证器主类

    整合所有验证功能，提供统一的验证接口。

    属性:
        param_validator: 参数验证器
        geo_validator: 岩土参数验证器

    使用示例:
        >>> validator = DataValidator()
        >>> report = validator.validate_input_data(data)
        >>> if not report.is_valid:
        ...     print(report)
    """

    def __init__(self):
        """初始化数据验证器"""
        self.param_validator = ParameterValidator()
        self.geo_validator = GeotechnicalValidator()
        self._custom_validators: Dict[str, Callable] = {}

    def register_validator(
        self,
        name: str,
        validator: Callable[[Any], ValidationResult]
    ) -> None:
        """
        注册自定义验证器

        参数:
            name: 验证器名称
            validator: 验证函数
        """
        self._custom_validators[name] = validator
        logger.debug(f"已注册自定义验证器: {name}")

    def validate(
        self,
        value: Any,
        validator_name: str,
        *args,
        **kwargs
    ) -> ValidationResult:
        """
        使用指定验证器进行验证

        参数:
            value: 待验证的值
            validator_name: 验证器名称
            *args, **kwargs: 传递给验证器的参数

        返回:
            ValidationResult: 验证结果
        """
        if validator_name in self._custom_validators:
            return self._custom_validators[validator_name](value, *args, **kwargs)

        # 内置验证器映射
        validators = {
            "positive": self.param_validator.validate_positive,
            "non_negative": self.param_validator.validate_non_negative,
            "finite": self.param_validator.validate_finite,
            "range": self.param_validator.validate_range,
        }

        if validator_name not in validators:
            raise ValueError(f"未知的验证器: {validator_name}")

        return validators[validator_name](value, *args, **kwargs)

    def validate_soil_parameters(
        self,
        soil_type: str,
        unit_weight: float,
        cohesion: float,
        friction_angle: float,
        elastic_modulus: float,
        poisson_ratio: float,
        strict: bool = False
    ) -> ValidationReport:
        """验证土体参数（委托给岩土验证器）"""
        return self.geo_validator.validate_soil_parameters(
            soil_type, unit_weight, cohesion, friction_angle,
            elastic_modulus, poisson_ratio, strict
        )

    def validate_layer_profile(
        self,
        depths: List[float],
        thicknesses: List[float]
    ) -> ValidationReport:
        """验证土层剖面（委托给岩土验证器）"""
        return self.geo_validator.validate_layer_profile(depths, thicknesses)

    def validate_bearing_capacity(
        self,
        bearing_capacity: float,
        applied_load: float,
        safety_factor: float = 2.0
    ) -> ValidationResult:
        """验证承载力（委托给岩土验证器）"""
        return self.geo_validator.validate_bearing_capacity(
            bearing_capacity, applied_load, safety_factor
        )

    def validate_numerical_stability(
        self,
        matrix: np.ndarray,
        field: str = "matrix"
    ) -> ValidationReport:
        """
        验证矩阵数值稳定性

        检查矩阵的条件数、奇异性等。

        参数:
            matrix: 待验证的矩阵
            field: 字段名称

        返回:
            ValidationReport: 验证报告
        """
        results: List[ValidationResult] = []

        # 检查是否为方阵
        if matrix.ndim != 2:
            results.append(ValidationResult(
                is_valid=False,
                level=ValidationLevel.ERROR,
                field=field,
                message="矩阵必须是二维的",
                value=matrix.ndim,
                expected=2
            ))
            return ValidationReport(results=results)

        # 检查NaN和Inf
        results.append(self.param_validator.validate_finite(matrix, f"{field}（有限性）"))

        if matrix.shape[0] == matrix.shape[1]:
            # 计算条件数
            try:
                cond = np.linalg.cond(matrix)
                if cond > 1e10:
                    results.append(ValidationResult(
                        is_valid=False,
                        level=ValidationLevel.ERROR,
                        field=f"{field}（条件数）",
                        message=f"矩阵条件数过大: {cond:.2e}，可能导致数值不稳定",
                        value=cond,
                        expected="< 1e10"
                    ))
                elif cond > 1e6:
                    results.append(ValidationResult(
                        is_valid=True,
                        level=ValidationLevel.WARNING,
                        field=f"{field}（条件数）",
                        message=f"矩阵条件数较大: {cond:.2e}，需注意数值精度",
                        value=cond,
                        expected="< 1e6"
                    ))
                else:
                    results.append(ValidationResult(
                        is_valid=True,
                        level=ValidationLevel.INFO,
                        field=f"{field}（条件数）",
                        message=f"矩阵条件数正常: {cond:.2e}",
                        value=cond
                    ))
            except np.linalg.LinAlgError:
                results.append(ValidationResult(
                    is_valid=False,
                    level=ValidationLevel.ERROR,
                    field=f"{field}（奇异性）",
                    message="矩阵为奇异矩阵，无法求解",
                    value="奇异",
                    expected="非奇异"
                ))

        return ValidationReport(results=results)
