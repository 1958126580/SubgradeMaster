"""
土工试验分析模块
================

本模块提供全面的土工试验数据分析功能，符合以下规范：
    - JTG 3430-2020 公路土工试验规程
    - GB/T 50123-2019 土工试验方法标准
    - ASTM D系列标准

功能分类:

1. 物理性质试验:
    - 含水率测定
    - 密度测定
    - 比重测定
    - 界限含水率（液限、塑限）
    - 颗粒分析（筛分、水析）

2. 力学性质试验:
    - 压缩试验
    - 直接剪切试验
    - 三轴压缩试验
    - 固结试验
    - 承载比(CBR)试验

3. 压实试验:
    - 击实试验
    - 压实度检测
    - 最优含水率确定

4. 渗透性试验:
    - 常水头渗透试验
    - 变水头渗透试验

5. 土体分类:
    - 统一土类分类法
    - AASHTO分类法
    - 中国公路土类分类

核心类:
    - SoilAnalyzer: 土工分析主类
    - PhysicalProperties: 物理性质分析
    - MechanicalProperties: 力学性质分析
    - CompactionAnalysis: 压实分析
    - SoilClassifier: 土体分类器

使用示例:
    >>> from subgrade_master.modules.soil_analysis import SoilAnalyzer
    >>> analyzer = SoilAnalyzer()
    >>> result = analyzer.analyze_compaction(water_content, dry_density)
"""

from subgrade_master.modules.soil_analysis.analyzer import SoilAnalyzer
from subgrade_master.modules.soil_analysis.physical import PhysicalProperties
from subgrade_master.modules.soil_analysis.mechanical import MechanicalProperties
from subgrade_master.modules.soil_analysis.compaction import CompactionAnalysis
from subgrade_master.modules.soil_analysis.classification import SoilClassifier
from subgrade_master.modules.soil_analysis.models import (
    SoilSample,
    GrainSizeData,
    CompactionTestResult,
    ShearTestResult,
    ConsolidationTestResult,
    TriaxialTestResult,
)

__all__ = [
    "SoilAnalyzer",
    "PhysicalProperties",
    "MechanicalProperties",
    "CompactionAnalysis",
    "SoilClassifier",
    "SoilSample",
    "GrainSizeData",
    "CompactionTestResult",
    "ShearTestResult",
    "ConsolidationTestResult",
    "TriaxialTestResult",
]
