"""
测试配置文件
============

提供测试所需的fixtures和配置。
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from subgrade_master.database.models import Base
from subgrade_master.database.session import DatabaseManager


@pytest.fixture(scope="session")
def engine():
    """创建测试数据库引擎"""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(scope="function")
def db_session(engine) -> Generator[Session, None, None]:
    """创建测试数据库会话"""
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture
def sample_soil_data():
    """土样测试数据"""
    return {
        "sample_id": "S001",
        "location": "K10+500",
        "depth": 2.5,
        "soil_type": "粉质黏土",
        "natural_moisture": 28.5,
        "liquid_limit": 38.2,
        "plastic_limit": 21.5,
        "specific_gravity": 2.70,
        "dry_density": 1.65,
        "cohesion": 25.0,
        "friction_angle": 18.0,
    }


@pytest.fixture
def sample_monitoring_points():
    """监测点测试数据"""
    return [
        {
            "point_id": "JC-01",
            "name": "沉降监测点1",
            "monitoring_type": "settlement",
            "x": 100.0,
            "y": 50.0,
            "z": 0.0,
        },
        {
            "point_id": "JC-02",
            "name": "沉降监测点2",
            "monitoring_type": "settlement",
            "x": 120.0,
            "y": 50.0,
            "z": 0.0,
        },
    ]


@pytest.fixture
def sample_settlement_data():
    """沉降测试数据"""
    # 模拟30天的沉降数据
    np.random.seed(42)
    days = np.arange(0, 30, 1)

    # 模拟双曲线沉降
    s_final = 0.1  # 最终沉降100mm
    a = 0.5
    b = 1 / s_final

    settlements = days / (a + b * days) + np.random.normal(0, 0.001, len(days))

    return {
        "times": days.tolist(),
        "settlements": settlements.tolist(),
    }


@pytest.fixture
def sample_load_data():
    """荷载测试数据"""
    return {
        "point_loads": [
            {"x": 0, "y": 0, "force": 100.0},  # 100 kN
            {"x": 2, "y": 0, "force": 100.0},
        ],
        "uniform_load": {
            "q": 20.0,  # 20 kPa
            "width": 3.0,
            "length": 6.0,
        },
    }


@pytest.fixture
def sample_time_series():
    """时间序列测试数据"""
    np.random.seed(42)
    n = 50
    t = np.linspace(0, 100, n)
    # 模拟沉降趋势 + 噪声
    values = -0.05 * (1 - np.exp(-t / 30)) + np.random.normal(0, 0.002, n)

    return {
        "times": t,
        "values": values,
    }
