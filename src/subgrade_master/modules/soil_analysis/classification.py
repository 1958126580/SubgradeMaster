"""
土体分类模块
============

本模块提供土体分类功能，支持多种分类标准：

1. 中国公路土分类 (JTG D30):
    - 按粒组含量分类
    - 按塑性指数分类
    - 特殊土识别

2. 统一土类分类法 (USCS):
    - 粗粒土分类
    - 细粒土分类
    - 有机土识别

3. AASHTO分类法:
    - A-1到A-7分类
    - 群指数计算

4. 路基土分类:
    - 按承载能力分类
    - 按填料适用性分类

参考规范:
    - JTG D30-2015 公路路基设计规范
    - ASTM D2487 统一土类分类标准
    - AASHTO M 145 土和土-骨料混合料分类
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np
from loguru import logger

from subgrade_master.modules.soil_analysis.models import (
    SoilSample,
    GrainSizeData,
    SoilType,
)


class USCSGroup(str, Enum):
    """统一土类分类法土组"""
    # 砾石类
    GW = "GW"   # 级配良好砾石
    GP = "GP"   # 级配不良砾石
    GM = "GM"   # 粉土质砾石
    GC = "GC"   # 粘土质砾石
    # 砂土类
    SW = "SW"   # 级配良好砂
    SP = "SP"   # 级配不良砂
    SM = "SM"   # 粉土质砂
    SC = "SC"   # 粘土质砂
    # 粉土和粘土类
    ML = "ML"   # 低液限粉土
    CL = "CL"   # 低液限粘土
    OL = "OL"   # 低液限有机土
    MH = "MH"   # 高液限粉土
    CH = "CH"   # 高液限粘土
    OH = "OH"   # 高液限有机土
    # 高有机质土
    PT = "PT"   # 泥炭


class AASHTOGroup(str, Enum):
    """AASHTO分类法土组"""
    A1a = "A-1-a"
    A1b = "A-1-b"
    A2_4 = "A-2-4"
    A2_5 = "A-2-5"
    A2_6 = "A-2-6"
    A2_7 = "A-2-7"
    A3 = "A-3"
    A4 = "A-4"
    A5 = "A-5"
    A6 = "A-6"
    A7_5 = "A-7-5"
    A7_6 = "A-7-6"


class ChinaSoilGroup(str, Enum):
    """中国公路土分类"""
    # 巨粒土
    BOULDER = "漂石土"
    COBBLE = "卵石土"
    # 粗粒土
    GRAVEL = "砾类土"
    SAND = "砂类土"
    # 细粒土
    SILT = "粉土"
    CLAY = "粘性土"
    # 特殊土
    LOESS = "黄土"
    SOFT_SOIL = "软土"
    EXPANSIVE = "膨胀土"
    SALINE = "盐渍土"
    FROZEN = "冻土"


@dataclass
class ClassificationResult:
    """
    土体分类结果

    属性:
        uscs_group: USCS分类
        uscs_name: USCS分类名称
        aashto_group: AASHTO分类
        group_index: 群指数
        china_group: 中国分类
        description: 土体描述
        engineering_properties: 工程性质评价
    """
    uscs_group: Optional[USCSGroup] = None
    uscs_name: Optional[str] = None
    aashto_group: Optional[AASHTOGroup] = None
    group_index: Optional[float] = None
    china_group: Optional[ChinaSoilGroup] = None
    description: str = ""
    engineering_properties: Dict[str, str] = None

    def __post_init__(self):
        if self.engineering_properties is None:
            self.engineering_properties = {}


class SoilClassifier:
    """
    土体分类器

    提供多标准土体分类功能。

    方法:
        classify_uscs: USCS统一土类分类
        classify_aashto: AASHTO分类
        classify_china: 中国公路土分类
        classify_all: 综合分类

    使用示例:
        >>> classifier = SoilClassifier()
        >>> result = classifier.classify_uscs(
        ...     gravel_content=5.0,
        ...     sand_content=35.0,
        ...     fines_content=60.0,
        ...     liquid_limit=45.0,
        ...     plasticity_index=22.0,
        ...     cu=None,
        ...     cc=None
        ... )
    """

    # USCS分类名称映射
    USCS_NAMES = {
        USCSGroup.GW: "级配良好砾石",
        USCSGroup.GP: "级配不良砾石",
        USCSGroup.GM: "粉土质砾石",
        USCSGroup.GC: "粘土质砾石",
        USCSGroup.SW: "级配良好砂",
        USCSGroup.SP: "级配不良砂",
        USCSGroup.SM: "粉土质砂",
        USCSGroup.SC: "粘土质砂",
        USCSGroup.ML: "低液限粉土",
        USCSGroup.CL: "低液限粘土",
        USCSGroup.OL: "低液限有机土",
        USCSGroup.MH: "高液限粉土",
        USCSGroup.CH: "高液限粘土",
        USCSGroup.OH: "高液限有机土",
        USCSGroup.PT: "泥炭",
    }

    def __init__(self):
        """初始化土体分类器"""
        logger.debug("土体分类器已初始化")

    def classify_uscs(
        self,
        gravel_content: float,
        sand_content: float,
        fines_content: float,
        liquid_limit: Optional[float] = None,
        plasticity_index: Optional[float] = None,
        cu: Optional[float] = None,
        cc: Optional[float] = None,
        organic_content: float = 0.0
    ) -> Tuple[USCSGroup, str]:
        """
        USCS统一土类分类

        参数:
            gravel_content: 砾石含量 (%)，粒径>4.75mm
            sand_content: 砂含量 (%)，0.075mm<粒径<4.75mm
            fines_content: 细粒含量 (%)，粒径<0.075mm
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数
            cu: 不均匀系数
            cc: 曲率系数
            organic_content: 有机质含量 (%)

        返回:
            (土组, 分类名称)
        """
        # 高有机质土
        if organic_content > 20:
            return USCSGroup.PT, self.USCS_NAMES[USCSGroup.PT]

        # 粗粒土：细粒含量 < 50%
        if fines_content < 50:
            # 砾石类：砾石含量 > 砂含量
            if gravel_content > sand_content:
                return self._classify_gravel(
                    fines_content, liquid_limit, plasticity_index, cu, cc
                )
            else:
                # 砂类
                return self._classify_sand(
                    fines_content, liquid_limit, plasticity_index, cu, cc
                )
        else:
            # 细粒土：细粒含量 >= 50%
            return self._classify_fines(
                liquid_limit, plasticity_index, organic_content
            )

    def _classify_gravel(
        self,
        fines_content: float,
        liquid_limit: Optional[float],
        plasticity_index: Optional[float],
        cu: Optional[float],
        cc: Optional[float]
    ) -> Tuple[USCSGroup, str]:
        """砾石类分类"""
        if fines_content < 5:
            # 清洁砾石
            if cu is not None and cc is not None:
                if cu >= 4 and 1 <= cc <= 3:
                    return USCSGroup.GW, self.USCS_NAMES[USCSGroup.GW]
            return USCSGroup.GP, self.USCS_NAMES[USCSGroup.GP]
        elif fines_content <= 12:
            # 边界情况，可能是双重符号
            if liquid_limit is not None and plasticity_index is not None:
                if self._is_above_a_line(liquid_limit, plasticity_index):
                    return USCSGroup.GC, self.USCS_NAMES[USCSGroup.GC]
                else:
                    return USCSGroup.GM, self.USCS_NAMES[USCSGroup.GM]
            return USCSGroup.GM, self.USCS_NAMES[USCSGroup.GM]
        else:
            # 细粒含量 > 12%
            if liquid_limit is not None and plasticity_index is not None:
                if self._is_above_a_line(liquid_limit, plasticity_index):
                    return USCSGroup.GC, self.USCS_NAMES[USCSGroup.GC]
                else:
                    return USCSGroup.GM, self.USCS_NAMES[USCSGroup.GM]
            return USCSGroup.GM, self.USCS_NAMES[USCSGroup.GM]

    def _classify_sand(
        self,
        fines_content: float,
        liquid_limit: Optional[float],
        plasticity_index: Optional[float],
        cu: Optional[float],
        cc: Optional[float]
    ) -> Tuple[USCSGroup, str]:
        """砂类分类"""
        if fines_content < 5:
            # 清洁砂
            if cu is not None and cc is not None:
                if cu >= 6 and 1 <= cc <= 3:
                    return USCSGroup.SW, self.USCS_NAMES[USCSGroup.SW]
            return USCSGroup.SP, self.USCS_NAMES[USCSGroup.SP]
        elif fines_content <= 12:
            # 边界情况
            if liquid_limit is not None and plasticity_index is not None:
                if self._is_above_a_line(liquid_limit, plasticity_index):
                    return USCSGroup.SC, self.USCS_NAMES[USCSGroup.SC]
                else:
                    return USCSGroup.SM, self.USCS_NAMES[USCSGroup.SM]
            return USCSGroup.SM, self.USCS_NAMES[USCSGroup.SM]
        else:
            # 细粒含量 > 12%
            if liquid_limit is not None and plasticity_index is not None:
                if self._is_above_a_line(liquid_limit, plasticity_index):
                    return USCSGroup.SC, self.USCS_NAMES[USCSGroup.SC]
                else:
                    return USCSGroup.SM, self.USCS_NAMES[USCSGroup.SM]
            return USCSGroup.SM, self.USCS_NAMES[USCSGroup.SM]

    def _classify_fines(
        self,
        liquid_limit: Optional[float],
        plasticity_index: Optional[float],
        organic_content: float = 0.0
    ) -> Tuple[USCSGroup, str]:
        """细粒土分类"""
        if liquid_limit is None or plasticity_index is None:
            return USCSGroup.ML, self.USCS_NAMES[USCSGroup.ML]

        is_organic = organic_content > 5

        if liquid_limit < 50:
            # 低液限
            if self._is_above_a_line(liquid_limit, plasticity_index):
                if is_organic:
                    return USCSGroup.OL, self.USCS_NAMES[USCSGroup.OL]
                return USCSGroup.CL, self.USCS_NAMES[USCSGroup.CL]
            else:
                if is_organic:
                    return USCSGroup.OL, self.USCS_NAMES[USCSGroup.OL]
                return USCSGroup.ML, self.USCS_NAMES[USCSGroup.ML]
        else:
            # 高液限
            if self._is_above_a_line(liquid_limit, plasticity_index):
                if is_organic:
                    return USCSGroup.OH, self.USCS_NAMES[USCSGroup.OH]
                return USCSGroup.CH, self.USCS_NAMES[USCSGroup.CH]
            else:
                if is_organic:
                    return USCSGroup.OH, self.USCS_NAMES[USCSGroup.OH]
                return USCSGroup.MH, self.USCS_NAMES[USCSGroup.MH]

    def _is_above_a_line(self, liquid_limit: float, plasticity_index: float) -> bool:
        """
        判断是否在A线以上

        A线方程: PI = 0.73 * (LL - 20)

        参数:
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数

        返回:
            是否在A线以上
        """
        a_line_pi = 0.73 * (liquid_limit - 20)
        return plasticity_index > a_line_pi

    def classify_aashto(
        self,
        passing_no10: float,
        passing_no40: float,
        passing_no200: float,
        liquid_limit: Optional[float] = None,
        plasticity_index: Optional[float] = None
    ) -> Tuple[AASHTOGroup, float]:
        """
        AASHTO土分类

        参数:
            passing_no10: 通过No.10筛(2.0mm)百分率 (%)
            passing_no40: 通过No.40筛(0.425mm)百分率 (%)
            passing_no200: 通过No.200筛(0.075mm)百分率 (%)
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数

        返回:
            (土组, 群指数)
        """
        ll = liquid_limit if liquid_limit is not None else 0
        pi = plasticity_index if plasticity_index is not None else 0

        # A-1组：砾石和砂
        if passing_no200 <= 25 and passing_no40 <= 50:
            if passing_no10 <= 50:
                return AASHTOGroup.A1a, 0
            else:
                return AASHTOGroup.A1b, 0

        # A-3组：细砂
        if passing_no200 <= 10 and pi <= 0:
            return AASHTOGroup.A3, 0

        # A-2组：砂砾与粉土或粘土
        if passing_no200 <= 35:
            if ll <= 40:
                if pi <= 10:
                    return AASHTOGroup.A2_4, self._compute_group_index(passing_no200, ll, pi)
                else:
                    return AASHTOGroup.A2_6, self._compute_group_index(passing_no200, ll, pi)
            else:
                if pi <= 10:
                    return AASHTOGroup.A2_5, self._compute_group_index(passing_no200, ll, pi)
                else:
                    return AASHTOGroup.A2_7, self._compute_group_index(passing_no200, ll, pi)

        # A-4到A-7组：粉土和粘土
        gi = self._compute_group_index(passing_no200, ll, pi)

        if ll <= 40:
            if pi <= 10:
                return AASHTOGroup.A4, gi
            else:
                return AASHTOGroup.A6, gi
        else:
            if pi <= ll - 30:
                return AASHTOGroup.A5, gi
            else:
                if pi <= ll - 30:
                    return AASHTOGroup.A7_5, gi
                else:
                    return AASHTOGroup.A7_6, gi

    def _compute_group_index(
        self,
        passing_no200: float,
        liquid_limit: float,
        plasticity_index: float
    ) -> float:
        """
        计算AASHTO群指数

        GI = (F-35) * [0.2 + 0.005*(LL-40)] + 0.01*(F-15)*(PI-10)

        参数:
            passing_no200: 通过No.200筛百分率 (%)
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数

        返回:
            群指数
        """
        F = passing_no200
        LL = liquid_limit
        PI = plasticity_index

        # 计算各项
        term1 = max(0, F - 35) * (0.2 + 0.005 * max(0, LL - 40))
        term2 = 0.01 * max(0, F - 15) * max(0, PI - 10)

        gi = term1 + term2

        return max(0, round(gi, 0))

    def classify_china(
        self,
        gravel_content: float,
        sand_content: float,
        silt_content: float,
        clay_content: float,
        liquid_limit: Optional[float] = None,
        plasticity_index: Optional[float] = None,
        max_particle_size: float = 0.0
    ) -> Tuple[ChinaSoilGroup, str]:
        """
        中国公路土分类

        参数:
            gravel_content: 砾石含量 (%)，粒径>2mm
            sand_content: 砂粒含量 (%)，0.075mm<粒径<2mm
            silt_content: 粉粒含量 (%)，0.005mm<粒径<0.075mm
            clay_content: 粘粒含量 (%)，粒径<0.005mm
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数
            max_particle_size: 最大粒径 (mm)

        返回:
            (土组, 描述)
        """
        # 巨粒土
        if max_particle_size > 200:
            return ChinaSoilGroup.BOULDER, "漂石土：颗粒直径大于200mm的颗粒超过50%"
        if max_particle_size > 60:
            return ChinaSoilGroup.COBBLE, "卵石土：颗粒直径60-200mm的颗粒超过50%"

        # 粗粒土
        fine_content = silt_content + clay_content
        if fine_content < 50:
            if gravel_content > sand_content:
                return ChinaSoilGroup.GRAVEL, f"砾类土：砾石含量{gravel_content:.1f}%"
            else:
                return ChinaSoilGroup.SAND, f"砂类土：砂粒含量{sand_content:.1f}%"

        # 细粒土
        if plasticity_index is not None:
            if plasticity_index < 10:
                return ChinaSoilGroup.SILT, f"粉土：塑性指数{plasticity_index:.1f}<10"
            elif plasticity_index < 17:
                return ChinaSoilGroup.CLAY, f"粉质粘土：塑性指数{plasticity_index:.1f}"
            else:
                return ChinaSoilGroup.CLAY, f"粘土：塑性指数{plasticity_index:.1f}>=17"

        # 默认返回粉土
        return ChinaSoilGroup.SILT, "粉土"

    def evaluate_subgrade_suitability(
        self,
        uscs_group: USCSGroup,
        liquid_limit: Optional[float] = None,
        plasticity_index: Optional[float] = None,
        cbr: Optional[float] = None
    ) -> Dict[str, str]:
        """
        评价路基填料适用性

        参数:
            uscs_group: USCS土组
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数
            cbr: CBR值 (%)

        返回:
            适用性评价字典
        """
        evaluation = {}

        # 按USCS分类评价
        excellent = [USCSGroup.GW, USCSGroup.SW]
        good = [USCSGroup.GP, USCSGroup.GM, USCSGroup.SP, USCSGroup.SM]
        fair = [USCSGroup.GC, USCSGroup.SC, USCSGroup.ML, USCSGroup.CL]
        poor = [USCSGroup.MH, USCSGroup.CH, USCSGroup.OL, USCSGroup.OH]
        unsuitable = [USCSGroup.PT]

        if uscs_group in excellent:
            evaluation["填料等级"] = "优秀"
            evaluation["建议用途"] = "路基各部位均可使用"
        elif uscs_group in good:
            evaluation["填料等级"] = "良好"
            evaluation["建议用途"] = "可用于路基下部填料"
        elif uscs_group in fair:
            evaluation["填料等级"] = "一般"
            evaluation["建议用途"] = "需改良后使用，或用于路基底部"
        elif uscs_group in poor:
            evaluation["填料等级"] = "差"
            evaluation["建议用途"] = "不宜直接用作路基填料，需处理"
        else:
            evaluation["填料等级"] = "不适用"
            evaluation["建议用途"] = "禁止用作路基填料"

        # CBR评价
        if cbr is not None:
            if cbr >= 8:
                evaluation["CBR评价"] = "满足高速公路路床要求"
            elif cbr >= 5:
                evaluation["CBR评价"] = "满足一般路床要求"
            elif cbr >= 3:
                evaluation["CBR评价"] = "满足路堤填料要求"
            else:
                evaluation["CBR评价"] = "不满足路基填料最低要求"

        # 液塑限评价
        if liquid_limit is not None:
            if liquid_limit > 50:
                evaluation["液限评价"] = "液限过高，不宜直接使用"
            elif liquid_limit > 40:
                evaluation["液限评价"] = "液限较高，需注意施工"
            else:
                evaluation["液限评价"] = "液限适宜"

        return evaluation

    def classify_all(
        self,
        gravel_content: float,
        sand_content: float,
        silt_content: float,
        clay_content: float,
        liquid_limit: Optional[float] = None,
        plasticity_index: Optional[float] = None,
        cu: Optional[float] = None,
        cc: Optional[float] = None,
        passing_no10: Optional[float] = None,
        passing_no40: Optional[float] = None,
        cbr: Optional[float] = None
    ) -> ClassificationResult:
        """
        综合分类

        参数:
            gravel_content: 砾石含量 (%)
            sand_content: 砂粒含量 (%)
            silt_content: 粉粒含量 (%)
            clay_content: 粘粒含量 (%)
            liquid_limit: 液限 (%)
            plasticity_index: 塑性指数
            cu: 不均匀系数
            cc: 曲率系数
            passing_no10: 通过No.10筛百分率 (%)
            passing_no40: 通过No.40筛百分率 (%)
            cbr: CBR值 (%)

        返回:
            ClassificationResult: 综合分类结果
        """
        fines_content = silt_content + clay_content

        # USCS分类
        uscs_group, uscs_name = self.classify_uscs(
            gravel_content, sand_content, fines_content,
            liquid_limit, plasticity_index, cu, cc
        )

        # AASHTO分类
        aashto_group = None
        group_index = None
        if passing_no10 is not None and passing_no40 is not None:
            passing_no200 = fines_content
            aashto_group, group_index = self.classify_aashto(
                passing_no10, passing_no40, passing_no200,
                liquid_limit, plasticity_index
            )

        # 中国分类
        china_group, description = self.classify_china(
            gravel_content, sand_content, silt_content, clay_content,
            liquid_limit, plasticity_index
        )

        # 工程性质评价
        engineering_properties = self.evaluate_subgrade_suitability(
            uscs_group, liquid_limit, plasticity_index, cbr
        )

        return ClassificationResult(
            uscs_group=uscs_group,
            uscs_name=uscs_name,
            aashto_group=aashto_group,
            group_index=group_index,
            china_group=china_group,
            description=description,
            engineering_properties=engineering_properties,
        )
