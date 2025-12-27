"""
API路由定义
===========

本模块定义FastAPI路由和端点。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from loguru import logger

from subgrade_master.api.schemas import (
    ResponseBase, PaginatedResponse, ErrorResponse,
    ProjectCreate, ProjectUpdate, ProjectResponse, ProjectStatistics,
    SoilSampleCreate, SoilSampleResponse,
    MonitoringPointCreate, MonitoringPointResponse,
    MeasurementCreate, MeasurementBatchCreate, MeasurementResponse,
    WarningEventResponse, WarningAcknowledge, WarningResolve,
    RiskEvaluationRequest, RiskAssessmentResponse,
    SettlementPredictionRequest, SettlementPredictionResponse,
    StressCalculationRequest, StressCalculationResponse,
    SystemStatistics,
)
from subgrade_master.database import (
    get_session, init_db,
    Project, ProjectStatus, SoilSample,
    MonitoringPointRecord, MeasurementRecord, WarningEventRecord,
    ProjectRepository, SoilSampleRepository,
    MonitoringPointRepository, MeasurementRepository, WarningEventRepository,
)
from subgrade_master.modules.risk_warning import RiskWarningManager
from subgrade_master.modules.settlement_prediction import SettlementPredictor
from subgrade_master.modules.load_calculation import StressCalculator


# ============== 依赖注入 ==============

def get_db_session():
    """获取数据库会话"""
    with get_session() as session:
        yield session


# ============== 项目路由 ==============

project_router = APIRouter(prefix="/projects", tags=["项目管理"])


@project_router.get("", response_model=PaginatedResponse)
async def list_projects(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    keyword: Optional[str] = Query(None, description="搜索关键词"),
    status: Optional[str] = Query(None, description="状态筛选"),
    session: Session = Depends(get_db_session)
):
    """
    获取项目列表

    支持分页和关键词搜索。
    """
    repo = ProjectRepository(session)

    # 搜索或获取全部
    if keyword or status:
        status_enum = ProjectStatus(status) if status else None
        projects = repo.search(keyword=keyword, status=status_enum)
    else:
        projects = repo.get_all(
            skip=(page - 1) * page_size,
            limit=page_size,
            order_by="created_at"
        )

    total = repo.count()

    return PaginatedResponse(
        total=total,
        page=page,
        page_size=page_size,
        data=[ProjectResponse.model_validate(p) for p in projects]
    )


@project_router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    data: ProjectCreate,
    session: Session = Depends(get_db_session)
):
    """
    创建新项目
    """
    repo = ProjectRepository(session)

    # 检查项目编号是否已存在
    if repo.get_by_code(data.project_code):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"项目编号 {data.project_code} 已存在"
        )

    project = Project(**data.model_dump())
    project = repo.create(project)

    logger.info(f"项目已创建: {project.project_code}")
    return ProjectResponse.model_validate(project)


@project_router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: int,
    session: Session = Depends(get_db_session)
):
    """
    获取项目详情
    """
    repo = ProjectRepository(session)
    project = repo.get(project_id)

    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"项目 {project_id} 不存在"
        )

    return ProjectResponse.model_validate(project)


@project_router.put("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: int,
    data: ProjectUpdate,
    session: Session = Depends(get_db_session)
):
    """
    更新项目信息
    """
    repo = ProjectRepository(session)

    update_data = data.model_dump(exclude_unset=True)
    if "status" in update_data and update_data["status"]:
        update_data["status"] = ProjectStatus(update_data["status"])

    project = repo.update(project_id, update_data)

    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"项目 {project_id} 不存在"
        )

    logger.info(f"项目已更新: {project.project_code}")
    return ProjectResponse.model_validate(project)


@project_router.delete("/{project_id}", response_model=ResponseBase)
async def delete_project(
    project_id: int,
    session: Session = Depends(get_db_session)
):
    """
    删除项目
    """
    repo = ProjectRepository(session)

    if not repo.delete(project_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"项目 {project_id} 不存在"
        )

    logger.info(f"项目已删除: {project_id}")
    return ResponseBase(message="项目已删除")


@project_router.get("/{project_id}/statistics", response_model=ProjectStatistics)
async def get_project_statistics(
    project_id: int,
    session: Session = Depends(get_db_session)
):
    """
    获取项目统计数据
    """
    # 获取项目
    project_repo = ProjectRepository(session)
    if not project_repo.get(project_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"项目 {project_id} 不存在"
        )

    # 统计监测点
    point_repo = MonitoringPointRepository(session)
    all_points = point_repo.get_by_project(project_id)
    active_points = point_repo.get_active_points(project_id)

    # 统计预警
    warning_repo = WarningEventRepository(session)
    all_warnings = warning_repo.get_by_project(project_id)
    active_warnings = warning_repo.get_active(project_id)

    # 统计测量
    measurement_count = 0
    latest_measurement = None
    for point in all_points:
        measurements = MeasurementRepository(session).get_by_point(point.id)
        measurement_count += len(measurements)
        if measurements:
            if latest_measurement is None or measurements[-1].timestamp > latest_measurement:
                latest_measurement = measurements[-1].timestamp

    return ProjectStatistics(
        total_monitoring_points=len(all_points),
        active_monitoring_points=len(active_points),
        total_measurements=measurement_count,
        latest_measurement=latest_measurement,
        active_warnings=len(active_warnings),
        total_warnings=len(all_warnings),
        overall_risk_level=None  # TODO: 计算综合风险等级
    )


# ============== 土样路由 ==============

soil_router = APIRouter(prefix="/projects/{project_id}/soil-samples", tags=["土样管理"])


@soil_router.get("", response_model=List[SoilSampleResponse])
async def list_soil_samples(
    project_id: int,
    soil_type: Optional[str] = Query(None, description="土类筛选"),
    session: Session = Depends(get_db_session)
):
    """
    获取项目土样列表
    """
    repo = SoilSampleRepository(session)

    if soil_type:
        samples = repo.get_by_soil_type(project_id, soil_type)
    else:
        samples = repo.get_by_project(project_id)

    return [SoilSampleResponse.model_validate(s) for s in samples]


@soil_router.post("", response_model=SoilSampleResponse, status_code=status.HTTP_201_CREATED)
async def create_soil_sample(
    project_id: int,
    data: SoilSampleCreate,
    session: Session = Depends(get_db_session)
):
    """
    创建土样记录
    """
    # 检查项目是否存在
    project_repo = ProjectRepository(session)
    if not project_repo.get(project_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"项目 {project_id} 不存在"
        )

    repo = SoilSampleRepository(session)

    # 检查样本编号是否已存在
    if repo.get_by_sample_id(project_id, data.sample_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"样本编号 {data.sample_id} 已存在"
        )

    sample = SoilSample(project_id=project_id, **data.model_dump())
    sample = repo.create(sample)

    logger.info(f"土样已创建: {sample.sample_id}")
    return SoilSampleResponse.model_validate(sample)


@soil_router.get("/{sample_id}", response_model=SoilSampleResponse)
async def get_soil_sample(
    project_id: int,
    sample_id: int,
    session: Session = Depends(get_db_session)
):
    """
    获取土样详情
    """
    repo = SoilSampleRepository(session)
    sample = repo.get(sample_id)

    if not sample or sample.project_id != project_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="土样不存在"
        )

    return SoilSampleResponse.model_validate(sample)


# ============== 监测点路由 ==============

monitoring_router = APIRouter(prefix="/projects/{project_id}/monitoring-points", tags=["监测点管理"])


@monitoring_router.get("", response_model=List[MonitoringPointResponse])
async def list_monitoring_points(
    project_id: int,
    monitoring_type: Optional[str] = Query(None, description="监测类型筛选"),
    active_only: bool = Query(False, description="仅显示活跃点"),
    session: Session = Depends(get_db_session)
):
    """
    获取项目监测点列表
    """
    repo = MonitoringPointRepository(session)

    if active_only:
        points = repo.get_active_points(project_id)
    elif monitoring_type:
        points = repo.get_by_type(project_id, monitoring_type)
    else:
        points = repo.get_by_project(project_id)

    return [MonitoringPointResponse.model_validate(p) for p in points]


@monitoring_router.post("", response_model=MonitoringPointResponse, status_code=status.HTTP_201_CREATED)
async def create_monitoring_point(
    project_id: int,
    data: MonitoringPointCreate,
    session: Session = Depends(get_db_session)
):
    """
    创建监测点
    """
    # 检查项目是否存在
    project_repo = ProjectRepository(session)
    if not project_repo.get(project_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"项目 {project_id} 不存在"
        )

    repo = MonitoringPointRepository(session)

    # 检查监测点编号是否已存在
    if repo.get_by_point_id(project_id, data.point_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"监测点编号 {data.point_id} 已存在"
        )

    point = MonitoringPointRecord(
        project_id=project_id,
        **data.model_dump()
    )
    point = repo.create(point)

    logger.info(f"监测点已创建: {point.point_id}")
    return MonitoringPointResponse.model_validate(point)


@monitoring_router.get("/{point_id}/measurements", response_model=List[MeasurementResponse])
async def list_measurements(
    project_id: int,
    point_id: int,
    start_time: Optional[datetime] = Query(None, description="开始时间"),
    end_time: Optional[datetime] = Query(None, description="结束时间"),
    session: Session = Depends(get_db_session)
):
    """
    获取监测点测量数据
    """
    # 验证监测点
    point_repo = MonitoringPointRepository(session)
    point = point_repo.get(point_id)

    if not point or point.project_id != project_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="监测点不存在"
        )

    repo = MeasurementRepository(session)
    measurements = repo.get_by_point(point_id, start_time, end_time)

    return [MeasurementResponse.model_validate(m) for m in measurements]


@monitoring_router.post("/{point_id}/measurements", response_model=MeasurementResponse, status_code=status.HTTP_201_CREATED)
async def create_measurement(
    project_id: int,
    point_id: int,
    data: MeasurementCreate,
    session: Session = Depends(get_db_session)
):
    """
    添加测量数据
    """
    # 验证监测点
    point_repo = MonitoringPointRepository(session)
    point = point_repo.get(point_id)

    if not point or point.project_id != project_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="监测点不存在"
        )

    repo = MeasurementRepository(session)

    # 计算累计值
    latest = repo.get_latest(point_id)
    cumulative = None
    rate = None

    if latest:
        if data.timestamp:
            dt = (data.timestamp - latest.timestamp).total_seconds() / 86400
        else:
            dt = (datetime.now() - latest.timestamp).total_seconds() / 86400

        if dt > 0:
            rate = (data.value - latest.value) * 1000 / dt  # mm/d

        # 从第一条数据计算累计值
        first = repo.get_by_point(point_id)[0] if repo.get_by_point(point_id) else None
        if first:
            cumulative = data.value - first.value

    measurement = MeasurementRecord(
        monitoring_point_id=point_id,
        timestamp=data.timestamp or datetime.now(),
        value=data.value,
        cumulative=cumulative,
        rate=rate,
        operator=data.operator,
        quality=data.quality,
        notes=data.notes
    )
    measurement = repo.create(measurement)

    logger.info(f"测量数据已添加: point={point.point_id}, value={data.value}")
    return MeasurementResponse.model_validate(measurement)


# ============== 预警路由 ==============

warning_router = APIRouter(prefix="/projects/{project_id}/warnings", tags=["预警管理"])


@warning_router.get("", response_model=List[WarningEventResponse])
async def list_warnings(
    project_id: int,
    level: Optional[str] = Query(None, description="等级筛选"),
    resolved: Optional[bool] = Query(None, description="是否已解决"),
    session: Session = Depends(get_db_session)
):
    """
    获取项目预警列表
    """
    repo = WarningEventRepository(session)

    if level:
        warnings = repo.get_by_level(level, project_id)
    else:
        warnings = repo.get_by_project(project_id, resolved)

    return [WarningEventResponse.model_validate(w) for w in warnings]


@warning_router.get("/active", response_model=List[WarningEventResponse])
async def list_active_warnings(
    project_id: int,
    session: Session = Depends(get_db_session)
):
    """
    获取活跃预警
    """
    repo = WarningEventRepository(session)
    warnings = repo.get_active(project_id)
    return [WarningEventResponse.model_validate(w) for w in warnings]


@warning_router.post("/{event_id}/acknowledge", response_model=ResponseBase)
async def acknowledge_warning(
    project_id: int,
    event_id: str,
    data: WarningAcknowledge,
    session: Session = Depends(get_db_session)
):
    """
    确认预警
    """
    repo = WarningEventRepository(session)

    if not repo.acknowledge(event_id, data.user):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="预警事件不存在"
        )

    logger.info(f"预警已确认: {event_id} by {data.user}")
    return ResponseBase(message="预警已确认")


@warning_router.post("/{event_id}/resolve", response_model=ResponseBase)
async def resolve_warning(
    project_id: int,
    event_id: str,
    data: WarningResolve,
    session: Session = Depends(get_db_session)
):
    """
    解决预警
    """
    repo = WarningEventRepository(session)

    if not repo.resolve(event_id, data.notes or ""):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="预警事件不存在"
        )

    logger.info(f"预警已解决: {event_id}")
    return ResponseBase(message="预警已解决")


# ============== 分析路由 ==============

analysis_router = APIRouter(prefix="/analysis", tags=["工程分析"])


@analysis_router.post("/risk-evaluation", response_model=RiskAssessmentResponse)
async def evaluate_risk(data: RiskEvaluationRequest):
    """
    执行风险评估

    根据提供的监测数据进行综合风险评估。
    """
    manager = RiskWarningManager()

    evaluation_data = data.model_dump(exclude_unset=True)
    assessment = manager.evaluate(evaluation_data)

    return RiskAssessmentResponse(
        assessment_id=assessment.assessment_id,
        timestamp=assessment.timestamp,
        overall_level=assessment.overall_level.value,
        overall_score=assessment.overall_score,
        indicators=[
            {
                "name": ind.name,
                "category": ind.category.value,
                "current_value": ind.current_value,
                "level": ind.get_level().value,
                "utilization": ind.get_utilization()
            }
            for ind in assessment.indicators
        ],
        factors=[
            {
                "factor_id": f.factor_id,
                "name": f.name,
                "category": f.category.value,
                "score": f.score,
                "weight": f.weight
            }
            for f in assessment.factors
        ],
        recommendations=assessment.recommendations
    )


@analysis_router.post("/settlement-prediction", response_model=SettlementPredictionResponse)
async def predict_settlement(data: SettlementPredictionRequest):
    """
    沉降预测

    使用双曲线、指数或浅冈法预测最终沉降。
    """
    import numpy as np

    predictor = SettlementPredictor()

    times = np.array(data.times)
    settlements = np.array(data.settlements)

    if data.method == "hyperbolic":
        result = predictor.predict_hyperbolic(times, settlements)
    elif data.method == "exponential":
        result = predictor.predict_exponential(times, settlements)
    elif data.method == "asaoka":
        result = predictor.predict_asaoka(times, settlements)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的预测方法: {data.method}"
        )

    # 预测未来值
    forecast_times = np.linspace(times[-1], times[-1] + data.forecast_days, 50)
    forecast_values = result.predict(forecast_times - times[0])
    confidence_interval = np.ones_like(forecast_values) * 0.05  # 简化的置信区间

    return SettlementPredictionResponse(
        method=data.method,
        predicted_final=result.predicted_final,
        days_to_stable=result.days_to_stable,
        r_squared=result.r_squared,
        forecast_times=forecast_times.tolist(),
        forecast_values=forecast_values.tolist(),
        confidence_interval=confidence_interval.tolist()
    )


@analysis_router.post("/stress-calculation", response_model=StressCalculationResponse)
async def calculate_stress(data: StressCalculationRequest):
    """
    应力计算

    使用Boussinesq理论计算地基中的附加应力。
    """
    calculator = StressCalculator()

    if data.load_type == "point":
        sigma_z = calculator.boussinesq_point_load(
            force=data.load_value,
            x=data.x - data.load_x,
            y=data.y - data.load_y,
            z=data.z
        )
        return StressCalculationResponse(sigma_z=sigma_z)

    elif data.load_type == "uniform":
        if not data.width or not data.length:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="均布荷载需要指定width和length"
            )

        result = calculator.rectangular_uniform_load(
            q=data.load_value,
            width=data.width,
            length=data.length,
            x=data.x - data.load_x,
            y=data.y - data.load_y,
            z=data.z
        )
        return StressCalculationResponse(
            sigma_z=result["sigma_z"],
            sigma_x=result.get("sigma_x"),
            sigma_y=result.get("sigma_y")
        )

    elif data.load_type == "circular":
        if not data.radius:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="圆形荷载需要指定radius"
            )

        import math
        r = math.sqrt((data.x - data.load_x)**2 + (data.y - data.load_y)**2)
        sigma_z = calculator.circular_uniform_load(
            q=data.load_value,
            radius=data.radius,
            r=r,
            z=data.z
        )
        return StressCalculationResponse(sigma_z=sigma_z)

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的荷载类型: {data.load_type}"
        )


# ============== 系统路由 ==============

system_router = APIRouter(prefix="/system", tags=["系统管理"])


@system_router.get("/health")
async def health_check():
    """
    健康检查
    """
    from subgrade_master.database import get_db

    db_healthy = get_db().health_check()

    return {
        "status": "healthy" if db_healthy else "degraded",
        "database": "connected" if db_healthy else "disconnected",
        "timestamp": datetime.now().isoformat()
    }


@system_router.get("/statistics", response_model=SystemStatistics)
async def get_system_statistics(
    session: Session = Depends(get_db_session)
):
    """
    获取系统统计信息
    """
    project_repo = ProjectRepository(session)
    warning_repo = WarningEventRepository(session)

    total_projects = project_repo.count()
    active_projects = len(project_repo.get_by_status(ProjectStatus.CONSTRUCTION))
    active_warnings = len(warning_repo.get_active())

    # 统计监测点和测量数据
    total_points = 0
    total_measurements = 0

    for project in project_repo.get_all(limit=1000):
        point_repo = MonitoringPointRepository(session)
        points = point_repo.get_by_project(project.id)
        total_points += len(points)

        measurement_repo = MeasurementRepository(session)
        for point in points:
            measurements = measurement_repo.get_by_point(point.id)
            total_measurements += len(measurements)

    return SystemStatistics(
        total_projects=total_projects,
        active_projects=active_projects,
        total_monitoring_points=total_points,
        total_measurements=total_measurements,
        active_warnings=active_warnings
    )
