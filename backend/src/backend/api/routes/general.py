# app/api/routes/general.py
"""General routes: jobs across stages, task lists, health, system information and logs."""

import logging
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect

from backend.controllers.general_controller import GeneralController
from backend.core.pipeline.engine.connections import manager
from backend.core.platform.config import settings
from backend.core.tenancy.identity.auth import current_project, require_websocket_token
from backend.dependencies.controller import get_general_controller

logger = logging.getLogger(__name__)

router = APIRouter( tags=["General"])


# WebSocket endpoint for real-time updates
# Authenticated like the /ws router (ISS-0046): the HTTP middleware does not see WebSockets.
@router.websocket("/ws/{client_id}", dependencies=[Depends(require_websocket_token)])
async def websocket_endpoint(websocket: WebSocket, client_id: str,
                             controller: GeneralController = Depends(get_general_controller)) -> None:
    """
    WebSocket endpoint for real-time job status updates
    """
    await manager.connect(websocket, client_id)
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            
            # Process message based on type
            if data.startswith("subscribe:"):
                job_id = data.split(":")[1]
                subscribed = await manager.subscribe_to_job(websocket, job_id)
                await manager.send_personal_message(
                    f"Subscribed to job {job_id}" if subscribed else f"Job {job_id} not found",
                    websocket
                )
            
            elif data.startswith("subscribe-execution:"):
                execution_id = data.split(":")[1]
                subscribed = await manager.subscribe_to_execution(websocket, execution_id)
                await manager.send_personal_message(
                    f"Subscribed to execution {execution_id}" if subscribed else f"Execution {execution_id} not found",
                    websocket
                )
            
            elif data.startswith("unsubscribe:"):
                job_id = data.split(":")[1]
                await manager.unsubscribe_from_job(websocket, job_id)
                await manager.send_personal_message(
                    f"Unsubscribed from job {job_id}", 
                    websocket
                )
            
            elif data == "status":
                # Send current status of all jobs
                status = await controller.get_system_status()
                await manager.send_personal_message(
                    str(status), 
                    websocket
                )
            
            elif data == "ping":
                await websocket.send_text("pong")
    
    except WebSocketDisconnect:
        manager.disconnect(websocket, client_id)
        logger.info(f"Client {client_id} disconnected")


@router.get("/jobs")
async def list_all_jobs(
    status: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
) -> dict[str, Any]:
    """Jobs of every type in the current project, newest first: this process's, then earlier ones from the run
    store (status ``interrupted`` when the server stopped while they ran; ISS-0004)."""
    from backend.dependencies.controller import get_orchestrator

    jobs = await get_orchestrator().list_jobs_with_history(status=status, limit=limit)
    return {"total": len(jobs), "jobs": jobs}


@router.get("/jobs/{job_id}")
async def get_job_record(job_id: str, request: Request) -> dict[str, Any]:
    """One job of the current project, live or stored."""
    from backend.dependencies.controller import get_orchestrator

    job = await get_orchestrator().job_record(job_id)
    if job is None or job.get("project_id") != current_project(request):
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job


# Root endpoint
@router.get("/")
async def root() -> dict[str, Any]:
    """
    Root endpoint with API information
    """
    return {
        "name": settings.APP_NAME,
        "version": "1.0.0",
        "description": "Modelwright",
        "docs_url": "/docs",
        "api_prefix": settings.API_V1_PREFIX,
        "websocket_url": "/ws/{client_id}",
        "endpoints": {
            "health": "/health",
            "system_info": "/system/info",
            "models": "/tasks/models/{category}",
            "datasets": "/task/datasets/{task_type}"
        }
    }

    
@router.get("/tasks/categories")
async def list_available_tasks(
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    List available finetuning tasks
    """
    try:
        tasks = controller.get_task_categories()
        return {"categories": tasks}
    except Exception as e:
        logger.error(f"Failed to list available tasks: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@router.get("/tasks")
async def list_available_task_types_by_query(
        category: str,
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    List available task types by category using a query parameter.
    """
    try:
        tasks = controller.get_tasks_by_category(category)
        return {"tasks": tasks}
    except Exception as e:
        logger.error(f"Failed to list available tasks: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
    
@router.get("/tasks/{category}")
async def list_available_task_types(
        category: str,
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    List available finetuning task types
    """
    try:
        tasks = controller.get_tasks_by_category(category)
        return {"tasks": tasks}
    except Exception as e:
        logger.error(f"Failed to list available tasks: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

# Available datasets endpoint
@router.get("/task/datasets/{task_type}")
async def list_available_datasets(
        task_type: str,
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    List available datasets
    """
    try:
        datasets = controller.get_task_datasets(task_type)
        return {"datasets": datasets}
    except Exception as e:
        logger.error(f"Failed to list available datasets: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@router.get("/tasks/datasets/{task_type}")
async def list_available_datasets_alias(
        task_type: str,
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    List available datasets. Alias kept for the frontend API service.
    """
    return await list_available_datasets(task_type, controller)

# Available models endpoint
@router.get("/tasks/models/{category}")
async def list_available_models(
    category: str,
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    List all available pre-trained models
    """
    try:
        models = controller.get_task_models(category)
        return {
            "models": models
            }
    except Exception as e:
        logger.error(f"Failed to list available models: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
    


# Health check endpoint
@router.get("/health")
async def health_check() -> dict[str, Any]:
    """
    Health check endpoint for monitoring
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0",
        "environment": settings.ENVIRONMENT
    }


# System info endpoint
@router.get("/system/info")
async def system_info() -> dict[str, Any]:
    """
    Get system information
    """
    import platform

    import psutil
    import torch
    
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "memory_total_gb": round(psutil.virtual_memory().total/(1024**3), 2),
        "memory_available_gb": round(psutil.virtual_memory().available/(1024**3), 2),
        "cpu_count": psutil.cpu_count(),
        "workers": settings.PIPELINE_WORKERS
    }


@router.get("/user/info")
async def user_info() -> dict[str, Any]:
    """
    Get current user information.
    """
    return {
        "user_id": "system",
        "name": "System User",
        "roles": ["admin"],
        "timestamp": datetime.now().isoformat()
    }


@router.get("/system/status")
async def system_status(
        controller: GeneralController = Depends(get_general_controller)
) -> dict[str, Any]:
    """
    Get live system status for dashboard monitoring.
    """
    return await controller.get_system_status()


@router.get("/system/metrics")
async def system_metrics() -> dict[str, Any]:
    """
    Get CPU, memory, disk, and optional GPU metrics.
    """
    import psutil

    from backend.core.pipeline.execution.gpus import gpu_devices

    metrics: dict[str, Any] = {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "cpu_count": psutil.cpu_count(),
        "memory": {
            "total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "available_gb": round(psutil.virtual_memory().available / (1024 ** 3), 2),
            "percent": psutil.virtual_memory().percent,
        },
        "disk": {
            "total_gb": round(psutil.disk_usage('/').total / (1024 ** 3), 2),
            "free_gb": round(psutil.disk_usage('/').free / (1024 ** 3), 2),
            "percent": psutil.disk_usage('/').percent,
        },
        "timestamp": datetime.now().isoformat(),
    }

    devices = [d.to_dict() for d in gpu_devices()]  # NVML: memory used by every process, not just this one
    metrics["gpu"] = {"count": len(devices), "devices": devices}

    return metrics


@router.get("/system/resources")
async def system_resources() -> dict[str, Any]:
    """
    Get available compute resources.
    """
    import psutil

    from backend.core.pipeline.execution.gpus import gpu_devices

    gpus = gpu_devices()

    return {
        "cpu": {
            "count": psutil.cpu_count(),
            "available_percent": max(0, 100 - psutil.cpu_percent(interval=0.1)),
        },
        "memory": {
            "available_gb": round(psutil.virtual_memory().available / (1024 ** 3), 2),
            "total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "gpu": {
            "available": bool(gpus),
            "count": len(gpus),
            "free_memory_gb": [g.memory_free_gb for g in gpus],
        },
        "workers": settings.PIPELINE_WORKERS,
    }


@router.get("/system/resource-usage")
async def system_resource_usage() -> dict[str, Any]:
    """
    Alias for current system metrics, kept for frontend compatibility.
    """
    return await system_metrics()


@router.get("/system/logs")
async def system_logs(tail: int = 100) -> dict[str, Any]:
    """
    Return recent application log lines when a local log file exists.
    """

    from backend.core.platform.config import settings as app_settings

    candidates = [
        app_settings.LOG_PATH / "app.log",
        app_settings.LOG_PATH / "platform.log",
    ]
    for path in candidates:
        if path.exists():
            lines = path.read_text(errors="replace").splitlines()
            return {
                "logs": lines[-tail:],
                "tail": tail,
                "source": str(path),
                "status": "success",
            }

    return {
        "logs": [],
        "tail": tail,
        "source": None,
        "status": "success",
        "message": "No local log file found",
    }


@router.post("/jobs/{job_id}/{action}")
async def control_job(job_id: UUID, action: Literal["pause", "resume", "stop"], request: Request) -> dict[str, Any]:
    """Pause, resume or stop the step running a job, or a background job of this process (Hub import, labeling)."""
    from backend.core.platform.background_jobs import JobControlError
    from backend.dependencies.controller import get_orchestrator
    from backend.dependencies.data import get_background_jobs

    background = get_background_jobs()
    if str(job_id) in background.running():
        try:
            return await background.control(str(job_id), action, current_project(request))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except JobControlError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        return await get_orchestrator().control_job(job_id, action)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
