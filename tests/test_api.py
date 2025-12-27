"""
API模块测试
===========

测试REST API端点。
"""

import pytest
from datetime import datetime
from fastapi.testclient import TestClient

from subgrade_master.api.app import app
from subgrade_master.database import init_db, get_db


@pytest.fixture(scope="module")
def client():
    """创建测试客户端"""
    # 使用内存数据库
    init_db("sqlite:///:memory:", create_tables=True)

    with TestClient(app) as client:
        yield client

    # 清理
    get_db().close()


class TestRootEndpoint:
    """根路径测试"""

    def test_root(self, client):
        """测试根路径"""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "SubgradeMaster API"
        assert "version" in data


class TestSystemEndpoints:
    """系统端点测试"""

    def test_health_check(self, client):
        """测试健康检查"""
        response = client.get("/api/v1/system/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]

    def test_statistics(self, client):
        """测试系统统计"""
        response = client.get("/api/v1/system/statistics")

        assert response.status_code == 200
        data = response.json()
        assert "total_projects" in data
        assert "active_warnings" in data


class TestProjectEndpoints:
    """项目端点测试"""

    def test_create_project(self, client):
        """测试创建项目"""
        project_data = {
            "project_code": "PRJ001",
            "name": "测试项目1",
            "description": "这是一个测试项目",
            "location": "北京市",
        }

        response = client.post("/api/v1/projects", json=project_data)

        assert response.status_code == 201
        data = response.json()
        assert data["project_code"] == "PRJ001"
        assert data["name"] == "测试项目1"

    def test_create_duplicate_project(self, client):
        """测试创建重复项目"""
        project_data = {
            "project_code": "PRJ002",
            "name": "测试项目2",
        }

        client.post("/api/v1/projects", json=project_data)
        response = client.post("/api/v1/projects", json=project_data)

        assert response.status_code == 400

    def test_list_projects(self, client):
        """测试获取项目列表"""
        response = client.get("/api/v1/projects")

        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert "total" in data
        assert isinstance(data["data"], list)

    def test_get_project(self, client):
        """测试获取项目详情"""
        # 先创建项目
        project_data = {
            "project_code": "PRJ003",
            "name": "测试项目3",
        }
        create_response = client.post("/api/v1/projects", json=project_data)
        project_id = create_response.json()["id"]

        # 获取详情
        response = client.get(f"/api/v1/projects/{project_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["project_code"] == "PRJ003"

    def test_get_nonexistent_project(self, client):
        """测试获取不存在的项目"""
        response = client.get("/api/v1/projects/99999")

        assert response.status_code == 404

    def test_update_project(self, client):
        """测试更新项目"""
        # 先创建项目
        project_data = {
            "project_code": "PRJ004",
            "name": "原始名称",
        }
        create_response = client.post("/api/v1/projects", json=project_data)
        project_id = create_response.json()["id"]

        # 更新项目
        update_data = {"name": "更新后的名称"}
        response = client.put(f"/api/v1/projects/{project_id}", json=update_data)

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "更新后的名称"

    def test_delete_project(self, client):
        """测试删除项目"""
        # 先创建项目
        project_data = {
            "project_code": "PRJ005",
            "name": "待删除项目",
        }
        create_response = client.post("/api/v1/projects", json=project_data)
        project_id = create_response.json()["id"]

        # 删除项目
        response = client.delete(f"/api/v1/projects/{project_id}")

        assert response.status_code == 200

        # 验证已删除
        get_response = client.get(f"/api/v1/projects/{project_id}")
        assert get_response.status_code == 404

    def test_project_statistics(self, client):
        """测试项目统计"""
        # 创建项目
        project_data = {
            "project_code": "PRJ006",
            "name": "统计测试项目",
        }
        create_response = client.post("/api/v1/projects", json=project_data)
        project_id = create_response.json()["id"]

        response = client.get(f"/api/v1/projects/{project_id}/statistics")

        assert response.status_code == 200
        data = response.json()
        assert "total_monitoring_points" in data
        assert "active_warnings" in data


class TestSoilSampleEndpoints:
    """土样端点测试"""

    @pytest.fixture
    def project_id(self, client):
        """创建测试项目"""
        project_data = {
            "project_code": "PRJ_SOIL",
            "name": "土样测试项目",
        }
        response = client.post("/api/v1/projects", json=project_data)
        return response.json()["id"]

    def test_create_soil_sample(self, client, project_id):
        """测试创建土样"""
        sample_data = {
            "sample_id": "S001",
            "location": "K10+500",
            "depth": 2.5,
            "soil_type": "粉质黏土",
            "natural_moisture": 28.5,
            "liquid_limit": 38.2,
            "plastic_limit": 21.5,
        }

        response = client.post(
            f"/api/v1/projects/{project_id}/soil-samples",
            json=sample_data
        )

        assert response.status_code == 201
        data = response.json()
        assert data["sample_id"] == "S001"

    def test_list_soil_samples(self, client, project_id):
        """测试获取土样列表"""
        response = client.get(f"/api/v1/projects/{project_id}/soil-samples")

        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestMonitoringPointEndpoints:
    """监测点端点测试"""

    @pytest.fixture
    def project_id(self, client):
        """创建测试项目"""
        project_data = {
            "project_code": "PRJ_MON",
            "name": "监测测试项目",
        }
        response = client.post("/api/v1/projects", json=project_data)
        return response.json()["id"]

    def test_create_monitoring_point(self, client, project_id):
        """测试创建监测点"""
        point_data = {
            "point_id": "JC-01",
            "name": "沉降监测点1",
            "monitoring_type": "settlement",
            "x": 100.0,
            "y": 50.0,
            "z": 0.0,
        }

        response = client.post(
            f"/api/v1/projects/{project_id}/monitoring-points",
            json=point_data
        )

        assert response.status_code == 201
        data = response.json()
        assert data["point_id"] == "JC-01"

    def test_list_monitoring_points(self, client, project_id):
        """测试获取监测点列表"""
        response = client.get(f"/api/v1/projects/{project_id}/monitoring-points")

        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_add_measurement(self, client, project_id):
        """测试添加测量数据"""
        # 先创建监测点
        point_data = {
            "point_id": "JC-02",
            "name": "沉降监测点2",
            "monitoring_type": "settlement",
            "x": 100.0, "y": 50.0, "z": 0.0,
        }
        point_response = client.post(
            f"/api/v1/projects/{project_id}/monitoring-points",
            json=point_data
        )
        point_id = point_response.json()["id"]

        # 添加测量数据
        measurement_data = {
            "value": -0.005,
            "operator": "张三",
        }
        response = client.post(
            f"/api/v1/projects/{project_id}/monitoring-points/{point_id}/measurements",
            json=measurement_data
        )

        assert response.status_code == 201
        data = response.json()
        assert data["value"] == -0.005


class TestAnalysisEndpoints:
    """分析端点测试"""

    def test_risk_evaluation(self, client):
        """测试风险评估"""
        eval_data = {
            "settlement_cumulative": 35.0,
            "settlement_rate": 2.0,
            "pore_pressure": 80.0,
        }

        response = client.post("/api/v1/analysis/risk-evaluation", json=eval_data)

        assert response.status_code == 200
        data = response.json()
        assert "overall_level" in data
        assert "overall_score" in data
        assert "recommendations" in data

    def test_settlement_prediction(self, client):
        """测试沉降预测"""
        import numpy as np
        np.random.seed(42)

        days = list(range(30))
        settlements = [d / (0.5 + 10 * d) + np.random.normal(0, 0.001) for d in days]

        pred_data = {
            "times": days,
            "settlements": settlements,
            "method": "hyperbolic",
            "forecast_days": 365,
        }

        response = client.post("/api/v1/analysis/settlement-prediction", json=pred_data)

        assert response.status_code == 200
        data = response.json()
        assert "predicted_final" in data
        assert "days_to_stable" in data

    def test_stress_calculation_point_load(self, client):
        """测试点荷载应力计算"""
        calc_data = {
            "load_type": "point",
            "load_value": 100.0,
            "x": 0.0,
            "y": 0.0,
            "z": 2.0,
            "load_x": 0.0,
            "load_y": 0.0,
        }

        response = client.post("/api/v1/analysis/stress-calculation", json=calc_data)

        assert response.status_code == 200
        data = response.json()
        assert "sigma_z" in data
        assert data["sigma_z"] > 0

    def test_stress_calculation_uniform_load(self, client):
        """测试均布荷载应力计算"""
        calc_data = {
            "load_type": "uniform",
            "load_value": 20.0,
            "x": 0.0,
            "y": 0.0,
            "z": 3.0,
            "load_x": 0.0,
            "load_y": 0.0,
            "width": 3.0,
            "length": 6.0,
        }

        response = client.post("/api/v1/analysis/stress-calculation", json=calc_data)

        assert response.status_code == 200
        data = response.json()
        assert "sigma_z" in data


class TestWarningEndpoints:
    """预警端点测试"""

    @pytest.fixture
    def project_id(self, client):
        """创建测试项目"""
        project_data = {
            "project_code": "PRJ_WARN",
            "name": "预警测试项目",
        }
        response = client.post("/api/v1/projects", json=project_data)
        return response.json()["id"]

    def test_list_warnings(self, client, project_id):
        """测试获取预警列表"""
        response = client.get(f"/api/v1/projects/{project_id}/warnings")

        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_list_active_warnings(self, client, project_id):
        """测试获取活跃预警"""
        response = client.get(f"/api/v1/projects/{project_id}/warnings/active")

        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestValidation:
    """请求验证测试"""

    def test_invalid_project_code(self, client):
        """测试无效项目编号"""
        project_data = {
            "project_code": "",  # 空编号
            "name": "测试项目",
        }

        response = client.post("/api/v1/projects", json=project_data)

        assert response.status_code == 422

    def test_invalid_monitoring_type(self, client):
        """测试无效监测类型"""
        # 先创建项目
        project_data = {
            "project_code": "PRJ_VAL",
            "name": "验证测试项目",
        }
        project_response = client.post("/api/v1/projects", json=project_data)
        project_id = project_response.json()["id"]

        point_data = {
            "point_id": "JC-01",
            "monitoring_type": "invalid_type",  # 无效类型
            "x": 0, "y": 0, "z": 0,
        }

        response = client.post(
            f"/api/v1/projects/{project_id}/monitoring-points",
            json=point_data
        )

        assert response.status_code == 422
