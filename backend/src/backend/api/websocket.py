# app/api/websocket.py
"""WebSocket connection manager and the /ws endpoints for live execution and job updates."""

import json
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from backend.core.pipeline.engine.connections import manager
from backend.core.tenancy.identity.auth import require_websocket_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ws", tags=["websocket"], dependencies=[Depends(require_websocket_token)])


def _socket_can(websocket: WebSocket, action: str) -> bool:
    principal = getattr(websocket.state, "principal", None)
    return principal is None or principal.can(action)  # None: a socket opened before auth existed (tests)





@router.websocket("/executions/{execution_id}")
async def websocket_execution_endpoint(websocket: WebSocket, execution_id: str) -> None:
    """
    WebSocket endpoint for real-time execution updates
    """
    client_id = f"exec_client_{id(websocket)}"
    
    try:
        await manager.connect(websocket, client_id)
        if not await manager.subscribe_to_execution(websocket, execution_id):
            await websocket.close(code=1008, reason="Execution not found")
            manager.disconnect(websocket, client_id)
            return
        
        # Send initial connection confirmation
        await websocket.send_text(json.dumps({
            "type": "connected",
            "execution_id": execution_id,
            "message": "Connected to execution updates"
        }))
        
        # Keep connection alive and listen for client messages
        while True:
            data = await websocket.receive_text()
            
            # Handle client messages
            try:
                message = json.loads(data)
                message_type = message.get("type")
                
                if message_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    
                elif message_type == "cancel" and not _socket_can(websocket, "run"):
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "message": "Your role does not allow stopping runs",
                    }))

                elif message_type == "cancel":
                    # Cancel execution
                    try:
                        from backend.dependencies.controller import get_orchestrator
                        orchestrator = get_orchestrator()
                        await orchestrator.cancel_execution(UUID(execution_id))
                        await websocket.send_text(json.dumps({
                            "type": "cancelled",
                            "execution_id": execution_id
                        }))
                    except Exception as e:
                        logger.error(f"Failed to cancel execution: {e}", exc_info=True)
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "message": f"Failed to cancel execution: {e!s}"
                        }))
                
                elif message_type == "status":
                    # Get current status
                    try:
                        from backend.dependencies.controller import get_orchestrator
                        orchestrator = get_orchestrator()
                        status = await orchestrator.get_execution_status(UUID(execution_id))
                        await websocket.send_text(json.dumps({
                            "type": "status",
                            "execution_id": execution_id,
                            "data": status
                        }))
                    except Exception as e:
                        logger.error(f"Failed to get status: {e}", exc_info=True)
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "message": f"Failed to get status: {e!s}"
                        }))
                        
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON message: {data}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON message"
                }))
                
    except WebSocketDisconnect:
        await manager.unsubscribe_from_execution(websocket, execution_id)
        manager.disconnect(websocket, client_id)
        logger.info(f"WebSocket disconnected for execution {execution_id}")


@router.websocket("/jobs/{job_id}")
async def websocket_job_endpoint(websocket: WebSocket, job_id: str) -> None:
    """
    WebSocket endpoint for real-time job updates
    """
    client_id = f"job_client_{id(websocket)}"
    
    try:
        await manager.connect(websocket, client_id)
        if not await manager.subscribe_to_job(websocket, job_id):
            await websocket.close(code=1008, reason="Job not found")
            manager.disconnect(websocket, client_id)
            return
        
        await websocket.send_text(json.dumps({
            "type": "connected",
            "job_id": job_id,
            "message": "Connected to job updates"
        }))
        
        # Keep connection alive and listen for client messages
        while True:
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                message_type = message.get("type")
                
                if message_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    
                elif message_type == "cancel":
                    # Cancel job
                    try:
                        from backend.dependencies.controller import get_orchestrator
                        orchestrator = get_orchestrator()
                        job_uuid = UUID(job_id)
                        job = orchestrator.get_job(job_uuid)
                        
                        if job and job.execution_id is not None:
                            await orchestrator.cancel_execution(job.execution_id)
                            await websocket.send_text(json.dumps({
                                "type": "cancelled",
                                "job_id": job_id
                            }))
                        else:
                            await websocket.send_text(json.dumps({
                                "type": "error",
                                "message": "Job not found or cannot be cancelled"
                            }))
                    except Exception as e:
                        logger.error(f"Failed to cancel job: {e}", exc_info=True)
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "message": f"Failed to cancel job: {e!s}"
                        }))
                
                elif message_type == "status":
                    # Get current status
                    try:
                        from backend.dependencies.controller import get_orchestrator
                        orchestrator = get_orchestrator()
                        job = orchestrator.get_job(UUID(job_id))
                        
                        if job:
                            await websocket.send_text(json.dumps({
                                "type": "status",
                                "job_id": job_id,
                                "data": {
                                    "status": job.status.value,
                                    "progress": job.progress,
                                    "result": job.result,
                                    "error": job.error
                                }
                            }))
                        else:
                            await websocket.send_text(json.dumps({
                                "type": "error",
                                "message": "Job not found"
                            }))
                    except Exception as e:
                        logger.error(f"Failed to get job status: {e}", exc_info=True)
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "message": f"Failed to get job status: {e!s}"
                        }))
                        
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON message: {data}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON message"
                }))
            
    except WebSocketDisconnect:
        await manager.unsubscribe_from_job(websocket, job_id)
        manager.disconnect(websocket, client_id)
        logger.info(f"WebSocket disconnected for job {job_id}")


@router.websocket("/client/{client_id}")
async def websocket_client_endpoint(websocket: WebSocket, client_id: str) -> None:
    """
    WebSocket endpoint for client-specific updates
    """
    try:
        await manager.connect(websocket, client_id)
        
        await websocket.send_text(json.dumps({
            "type": "connected",
            "client_id": client_id,
            "message": "Connected to client updates"
        }))
        
        # Keep connection alive
        while True:
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                message_type = message.get("type")
                
                if message_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                elif message_type == "subscribe":
                    # Subscribe to specific execution or job
                    target_type = message.get("target_type")
                    target_id = message.get("target_id")
                    
                    if target_type == "execution":
                        await manager.subscribe_to_execution(websocket, target_id)
                        await websocket.send_text(json.dumps({
                            "type": "subscribed",
                            "target_type": "execution",
                            "target_id": target_id
                        }))
                    elif target_type == "job":
                        await manager.subscribe_to_job(websocket, target_id)
                        await websocket.send_text(json.dumps({
                            "type": "subscribed",
                            "target_type": "job",
                            "target_id": target_id
                        }))
                        
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON message: {data}")
                
    except WebSocketDisconnect:
        manager.disconnect(websocket, client_id)
        logger.info(f"WebSocket disconnected for client {client_id}")