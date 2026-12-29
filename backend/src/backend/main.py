"""FastAPI application: lifespan (orchestrator start/stop), routers under /api/v1, exception handlers."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import datetime

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.api.http_cache import ReferenceCacheMiddleware
from backend.api.planned import router as planned_routes
from backend.api.project_scope import job_in_project
from backend.api.routes import assistant as assistant_routes
from backend.api.routes import audit as audit_routes
from backend.api.routes import auth as auth_routes
from backend.api.routes import automations as automations_routes
from backend.api.routes import batch_inference as batch_inference_routes
from backend.api.routes import bundles as bundles_routes
from backend.api.routes import checkpoints as checkpoints_routes
from backend.api.routes import classroom as classroom_routes
from backend.api.routes import collaboration as collaboration_routes
from backend.api.routes import comparisons as comparisons_routes
from backend.api.routes import compute as compute_routes
from backend.api.routes import (
    data_collection,
    deployment,
    finetuning,
    optimization,
    pipeline,
    preprocessing,
    tokenization,
    training,
)
from backend.api.routes import data_generators as data_generators_routes
from backend.api.routes import data_pipelines as data_pipelines_routes
from backend.api.routes import data_sources as data_sources_routes
from backend.api.routes import datasets as datasets_routes
from backend.api.routes import evaluation as evaluation_routes
from backend.api.routes import experiments as experiments_routes
from backend.api.routes import federated as federated_routes
from backend.api.routes import general as general_router
from backend.api.routes import labeling as labeling_routes
from backend.api.routes import model_graph_steps as model_graph_step_routes
from backend.api.routes import model_import as model_import_routes
from backend.api.routes import model_studio as model_studio_routes
from backend.api.routes import model_studio_authoring as model_studio_authoring_routes
from backend.api.routes import models as models_routes
from backend.api.routes import monitoring as monitoring_routes
from backend.api.routes import plugins as plugins_routes
from backend.api.routes import projects as projects_routes
from backend.api.routes import recipes as recipes_routes
from backend.api.routes import rollouts as rollouts_routes
from backend.api.routes import run_actions as run_actions_routes
from backend.api.routes import runs as runs_routes
from backend.api.routes import sample_projects as sample_projects_routes
from backend.api.routes import sdk as sdk_routes
from backend.api.routes import secrets as secrets_routes
from backend.api.routes import settings as settings_router
from backend.api.routes import sweeps as sweeps_routes
from backend.api.routes import workspace as workspace_routes
from backend.api.websocket import router as websocket_router
from backend.core.engines.model_import import reset_import_analysis_store
from backend.core.features.assistant import reset_assistant_store
from backend.core.features.automations import get_automation_store, reset_automation_store, run_scheduler
from backend.core.features.bundles.import_store import reset_import_store
from backend.core.features.checkpoints.store import reset_project_settings_store
from backend.core.features.classroom import reset_classroom_store
from backend.core.features.collaboration.store import reset_collaboration_store
from backend.core.features.data_sources import get_data_source_store, reset_data_source_store
from backend.core.features.experiments import reset_experiment_store
from backend.core.features.federated import get_federated_store, reset_federated_store
from backend.core.features.labeling import reset_labeling_store
from backend.core.features.monitoring import reset_monitoring_store, run_collector
from backend.core.features.plugins import get_plugin_registry
from backend.core.features.registry.store import reset_registry_store
from backend.core.features.rollouts import reset_rollout_store
from backend.core.features.sweeps import reset_sweep_store
from backend.core.features.workspace.store import reset_workspace_store
from backend.core.pipeline.compute.join import run_redeemer
from backend.core.pipeline.compute.registration_store import reset_registration_store
from backend.core.pipeline.compute.samples import reset_sample_store, run_sampler
from backend.core.pipeline.engine.connections import manager as websocket_manager
from backend.core.pipeline.step_resources import reset_step_resource_store
from backend.core.platform.config import settings
from backend.core.platform.exceptions import PlatformException
from backend.core.platform.logging_config import setup_logging
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.auth import TokenAuthMiddleware
from backend.core.tenancy.identity.store import reset_identity_store
from backend.core.tenancy.preferences import reset_preference_store
from backend.core.tenancy.secrets.store import reset_secret_store
from backend.dependencies.controller import get_orchestrator
from backend.dependencies.ship import build_collector
from backend.dependencies.studio import make_automation_service
from backend.dependencies.training import (
    get_experiment_service,
    get_sweep_service,
    shutdown_experiment_service,
    shutdown_sweep_service,
)
from backend.seed.startup import seed_on_first_start

# Setup logging
logger = setup_logging(log_file=str(settings.LOG_PATH / "app.log"))

# WebSocket connection manager
manager = websocket_manager


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Lifespan context manager for startup and shutdown events
    """
    # Startup
    logger.info("Starting Modelwright...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info("API Version: v1")
    auth.check_configuration()
    
    # Plugins (d18 §6): enabled ones register their components and targets; a broken plugin is recorded, not fatal.
    # Before the orchestrator: a plugin may add the execution backend it starts on (D27 §5).
    await asyncio.to_thread(get_plugin_registry().startup)

    # Initialize orchestrator
    # The same instance the API routes use (via get_orchestrator); a separate
    # one here would be started while the routes ran pipelines on another.
    orchestrator = get_orchestrator()
    await orchestrator.start()
    app.state.orchestrator = orchestrator
    logger.info("Pipeline orchestrator initialized and started")

    # Machine utilisation history for the Compute screen (one sample every 5 minutes).
    app.state.utilization_sampler = asyncio.create_task(run_sampler(orchestrator))
    # Answers the join tokens of new worker machines (shared-memory mode only; returns at once otherwise).
    app.state.join_redeemer = asyncio.create_task(run_redeemer(orchestrator))

    # Hub imports whose run died with the previous process (ISS-0151, ISS-0200); their runs and jobs rows are marked
    # interrupted by the run store above.
    try:
        failed_imports = await get_data_source_store().fail_unfinished()
        if failed_imports:
            logger.warning("Marked %d Hub import(s) interrupted by a server restart as failed", failed_imports)
    except SQLAlchemyError as exc:
        logger.error("Could not mark unfinished Hub imports: %s", exc)

    # Federated jobs run in this process only: one left running by the previous process cannot continue.
    try:
        if failed_jobs := await get_federated_store().fail_unfinished():
            logger.warning("Marked %d federated job(s) interrupted by a server restart as failed", failed_jobs)
    except SQLAlchemyError as exc:
        logger.error("Could not mark unfinished federated jobs: %s", exc)

    # Sweeps left running by a previous process continue (their lost trials are marked failed).
    try:
        await get_sweep_service().resume_unfinished()
    except SQLAlchemyError as exc:
        logger.error("Could not resume sweeps: %s", exc)
    try:
        await get_experiment_service().resume_unfinished()
    except SQLAlchemyError as exc:
        logger.error("Could not resume experiments: %s", exc)
    # Deployment metrics, drift, alerts and rollout steps (core/features/monitoring/collector.py); 0 seconds = off.
    if settings.MONITORING_INTERVAL_SECONDS > 0:
        app.state.metrics_collector = asyncio.create_task(run_collector(build_collector))
    # Automations: check triggers and finish runs whose pipeline run ended (core/features/automations/scheduler.py).
    app.state.automation_scheduler = asyncio.create_task(run_scheduler(get_automation_store, make_automation_service))
    # Demo data on first start (SEED_DEMO_ON_FIRST_START, off by default; backend/seed/startup.py).
    app.state.demo_seed = asyncio.create_task(seed_on_first_start(app))

    # Initialize database connections
    # await initialize_database(app)
    
    # Load configurations
    await load_configurations(app)
    
    logger.info("Application startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Modelwright...")
    
    for name in ("utilization_sampler", "join_redeemer", "demo_seed"):
        background = getattr(app.state, name, None)
        if background is not None:
            background.cancel()
            with suppress(asyncio.CancelledError):
                await background

    await shutdown_sweep_service()
    await shutdown_experiment_service()
    await federated_routes.shutdown_federated_service()
    await model_studio_routes.get_model_studio_controller().close_live()  # save live rooms' pending revisions
    for task_name in ("utilization_sampler", "metrics_collector"):
        task = getattr(app.state, task_name, None)
    for name in ("utilization_sampler", "automation_scheduler"):
        task = getattr(app.state, name, None)
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    # Stop orchestrator
    if hasattr(app.state, 'orchestrator'):
        await app.state.orchestrator.stop()
        logger.info("Pipeline orchestrator stopped")
    
    # Cleanup resources
    await cleanup_resources(app)
    await reset_identity_store()
    await reset_workspace_store()
    await reset_collaboration_store()
    await reset_registry_store()
    await reset_audit_store()
    await reset_registration_store()
    await reset_import_store()
    await reset_secret_store()
    await reset_labeling_store()
    await reset_data_source_store()
    await reset_sample_store()
    await reset_sweep_store()
    await reset_experiment_store()
    await reset_step_resource_store()
    await reset_project_settings_store()
    await reset_monitoring_store()
    await reset_rollout_store()
    await reset_classroom_store()
    await reset_federated_store()
    await reset_automation_store()
    await reset_assistant_store()
    await reset_import_analysis_store()
    await reset_preference_store()
    logger.info("Application shutdown complete")


# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="A comprehensive platform for fine-tuning Large Language Models",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    # Routes naming a job answer only for the request's project (ISS-0046).
    dependencies=[Depends(job_in_project)],
)

# Reference data (catalogs, templates, types) is cached by the browser. Added first, so it sits inside the token check.
app.add_middleware(ReferenceCacheMiddleware, prefix=settings.API_V1_PREFIX, revalidate_only=settings.DEBUG)

# API tokens (ISS-0001). Added before CORS so CORS wraps it and a 401 still carries the CORS headers.
app.add_middleware(TokenAuthMiddleware, prefix=settings.API_V1_PREFIX)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(data_collection.router, prefix=settings.API_V1_PREFIX)
app.include_router(preprocessing.router, prefix=settings.API_V1_PREFIX)
app.include_router(datasets_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(tokenization.router, prefix=settings.API_V1_PREFIX)
app.include_router(training.router, prefix=settings.API_V1_PREFIX)
app.include_router(finetuning.router, prefix=settings.API_V1_PREFIX)
app.include_router(optimization.router, prefix=settings.API_V1_PREFIX)
app.include_router(deployment.router, prefix=settings.API_V1_PREFIX)
app.include_router(evaluation_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(batch_inference_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(model_graph_step_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(run_actions_routes.router, prefix=settings.API_V1_PREFIX)  # before pipeline: its {action} route
app.include_router(pipeline.router, prefix=settings.API_V1_PREFIX)
app.include_router(runs_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(recipes_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(comparisons_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(settings_router.router, prefix=settings.API_V1_PREFIX)
app.include_router(general_router.router, prefix=settings.API_V1_PREFIX)
app.include_router(auth_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(projects_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(workspace_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(collaboration_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(models_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(audit_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(secrets_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(plugins_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(compute_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(sdk_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(classroom_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(federated_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(bundles_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(labeling_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(data_sources_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(data_pipelines_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(data_generators_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(sweeps_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(experiments_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(checkpoints_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(monitoring_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(rollouts_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(model_studio_routes.studio_router, prefix=settings.API_V1_PREFIX)
app.include_router(model_studio_authoring_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(model_import_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(sample_projects_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(automations_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(assistant_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(model_studio_routes.graphs_router, prefix=settings.API_V1_PREFIX)
app.include_router(model_studio_routes.live_router, prefix=settings.API_V1_PREFIX)
# Planned contracts for the proposed screens (docs/design/d21): documented in /docs, answer 501. Last, so real routes win.
app.include_router(planned_routes.router, prefix=settings.API_V1_PREFIX)
# Live updates for the UI: /ws/client/{id}, /ws/executions/{id}, /ws/jobs/{id}
app.include_router(websocket_router)

# Global exception handlers


@app.exception_handler(PlatformException)
async def platform_exception_handler(request: Request, exc: PlatformException) -> JSONResponse:
    """Handle platform-specific exceptions"""
    logger.error(f"Platform exception: {exc.message}", exc_info=True)
    return JSONResponse(
        status_code=exc.code,
        content={
            "error": exc.message,
            "code": exc.code,
            "timestamp": datetime.now().isoformat()
        }
    )


@app.exception_handler(SQLAlchemyError)
async def store_exception_handler(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    """A store that is busy ('database is locked') or down answers 503, never a 500 or a false 403 (ISS-0221)."""
    logger.error("Store error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The database is busy or unavailable; try again in a moment"},
        headers={"Retry-After": "2"},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle general exceptions"""
    logger.error(f"Unexpected error: {exc!s}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc) if settings.DEBUG else "An unexpected error occurred",
            "timestamp": datetime.now().isoformat()
        }
    )


# Startup helper functions
async def initialize_database(app: FastAPI) -> None:
    """
    Initialize database connections
    """
    try:
        # Check if database is configured
        if hasattr(settings, 'DATABASE_URL') and settings.DATABASE_URL:
            from sqlalchemy import text
            from sqlalchemy.ext.asyncio import create_async_engine
            
            # Create async engine
            engine = create_async_engine(
                settings.DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://"),
                echo=settings.DEBUG,
                pool_size=20,
                max_overflow=10
            )
            
            # Test connection
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            
            # Store engine in app state
            app.state.db_engine = engine
            
            logger.info("Database initialized successfully")
        else:
            logger.warning("Database URL not configured, skipping database initialization")
            
    except Exception as e:
        logger.error(f"Failed to initialize database: {e!s}")
        if settings.ENVIRONMENT == "production":
            raise
        else:
            logger.warning("Continuing without database connection")


async def load_configurations(app: FastAPI) -> None:
    """
    Load additional configurations
    """
    import json
    from pathlib import Path
    
    # Initialize configs dict in app state
    if not hasattr(app.state, 'config'):
        app.state.configs = {}
    
    config_path = Path("./app/config")
    if config_path.exists():
        for config_file in config_path.glob("*.json"):
            try:
                with open(config_file) as f:
                    config = json.load(f)
                    app.state.configs[config_file.stem] = config
                logger.info(f"Loaded configuration: {config_file.stem}")
            except Exception as e:
                logger.error(f"Failed to load config {config_file}: {e}")
                raise e
        
        logger.info(f"Loaded {len(app.state.configs)} configuration files")
    else:
        logger.info("No configuration files found in ./app/config")


async def cleanup_resources(app: FastAPI) -> None:
    """
    Cleanup resources on shutdown
    """
    logger.info("Cleaning up resources...")
    
    # Close database connections
    if hasattr(app.state, 'db_engine'):
        await app.state.db_engine.dispose()
        logger.info("Database connections closed")
    
    # Clear job storage if exists
    if hasattr(app.state, 'jobs'):
        app.state.jobs.clear()
    
    logger.info("Cleanup completed")


# Middleware for request logging
@app.middleware("http")
async def log_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """
    Log all incoming requests
    """
    start_time = datetime.now()
    
    # Log request
    logger.info(f"Request: {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Log response
    duration = (datetime.now() - start_time).total_seconds()
    logger.info(f"Response: {response.status_code} - Duration: {duration:.3f}s")
    
    # Add duration header
    response.headers["X-Response-Time"] = str(duration)
    
    return response


# If running directly
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level="info"
    )