"""WebSocket connection manager: live execution and job updates pushed to the browser.

Lives in the engine because handlers and the orchestrator publish through `manager`; the routes that accept sockets are
in `api/websocket.py`.
"""

import json
import logging
from collections.abc import Callable
from typing import Any

from fastapi import WebSocket

from backend.core.tenancy.identity.auth import websocket_subprotocol
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)


def socket_project(websocket: WebSocket) -> str:
    """The project a socket was opened in (``require_websocket_token`` sets it)."""
    return getattr(websocket.state, "project_id", None) or DEFAULT_PROJECT


class ConnectionManager:
    """WebSocket connection manager for real-time updates"""

    def __init__(self) -> None:
        self.active_connections: dict[str, set[WebSocket]] = {}
        self.execution_subscribers: dict[str, set[WebSocket]] = {}
        self.job_subscribers: dict[str, set[WebSocket]] = {}
        # Set at startup by `dependencies.controller`; the manager asks it which project owns a run or job.
        self.orchestrator_provider: Callable[[], Any] | None = None

    def _orchestrator(self) -> Any:
        if self.orchestrator_provider is None:
            raise RuntimeError("ConnectionManager has no orchestrator bound; set manager.orchestrator_provider")
        return self.orchestrator_provider()

    async def connect(self, websocket: WebSocket, client_id: str) -> None:
        """Connect a client"""
        await websocket.accept(subprotocol=websocket_subprotocol(websocket))
        if client_id not in self.active_connections:
            self.active_connections[client_id] = set()
        self.active_connections[client_id].add(websocket)
        logger.info(f"Client {client_id} connected")

    def disconnect(self, websocket: WebSocket, client_id: str) -> None:
        """Disconnect a client"""
        if client_id in self.active_connections:
            self.active_connections[client_id].discard(websocket)
            if not self.active_connections[client_id]:
                del self.active_connections[client_id]
        logger.info(f"Client {client_id} disconnected")

    async def subscribe_to_execution(self, websocket: WebSocket, execution_id: str) -> bool:
        """Subscribe to execution updates; refused (False) for a run of another project (ISS-0046)."""
        project = await self._orchestrator().execution_project(execution_id)
        if project is not None and project != socket_project(websocket):
            logger.info("Refused a subscription to execution %s from another project", execution_id)
            return False
        if execution_id not in self.execution_subscribers:
            self.execution_subscribers[execution_id] = set()
        self.execution_subscribers[execution_id].add(websocket)
        logger.debug(f"WebSocket subscribed to execution {execution_id}")
        return True

    async def unsubscribe_from_execution(self, websocket: WebSocket, execution_id: str) -> None:
        """Unsubscribe from execution updates"""
        if execution_id in self.execution_subscribers:
            self.execution_subscribers[execution_id].discard(websocket)
            if not self.execution_subscribers[execution_id]:
                del self.execution_subscribers[execution_id]
            logger.debug(f"WebSocket unsubscribed from execution {execution_id}")

    async def subscribe_to_job(self, websocket: WebSocket, job_id: str) -> bool:
        """Subscribe to job updates; refused (False) for a job of another project (ISS-0046)."""
        project = self._orchestrator().job_project(job_id)
        if project is not None and project != socket_project(websocket):
            logger.info("Refused a subscription to job %s from another project", job_id)
            return False
        if job_id not in self.job_subscribers:
            self.job_subscribers[job_id] = set()
        self.job_subscribers[job_id].add(websocket)
        logger.debug(f"WebSocket subscribed to job {job_id}")
        return True

    async def unsubscribe_from_job(self, websocket: WebSocket, job_id: str) -> None:
        """Unsubscribe from job updates"""
        if job_id in self.job_subscribers:
            self.job_subscribers[job_id].discard(websocket)
            if not self.job_subscribers[job_id]:
                del self.job_subscribers[job_id]
            logger.debug(f"WebSocket unsubscribed from job {job_id}")

    async def broadcast_execution_update(self, execution_id: str, data: dict[str, Any]) -> None:
        """Broadcast execution update to subscribers"""
        if execution_id in self.execution_subscribers:
            message = json.dumps({"type": "execution_update", "execution_id": execution_id, "data": data})
            disconnected = []
            for websocket in self.execution_subscribers[execution_id]:
                try:
                    await websocket.send_text(message)
                except Exception as e:
                    logger.error(f"Failed to send execution update: {e}", exc_info=True)
                    disconnected.append(websocket)

            # Clean up disconnected websockets
            for ws in disconnected:
                await self.unsubscribe_from_execution(ws, execution_id)

    async def broadcast_job_update(self, job_id: str, data: dict[str, Any]) -> None:
        """Broadcast job update to subscribers"""
        if job_id in self.job_subscribers:
            message = json.dumps({"type": "job_update", "job_id": job_id, "data": data})
            disconnected = []
            for websocket in self.job_subscribers[job_id]:
                try:
                    await websocket.send_text(message)
                except Exception as e:
                    logger.error(f"Failed to send job update: {e}", exc_info=True)
                    disconnected.append(websocket)

            # Clean up disconnected websockets
            for ws in disconnected:
                await self.unsubscribe_from_job(ws, job_id)

    async def broadcast_to_client(self, client_id: str, data: dict[str, Any]) -> None:
        """Broadcast to all connections of a client"""
        if client_id in self.active_connections:
            message = json.dumps(data)
            disconnected = []
            for websocket in self.active_connections[client_id]:
                try:
                    await websocket.send_text(message)
                except Exception as e:
                    logger.error(f"Failed to send message to client {client_id}: {e}", exc_info=True)
                    disconnected.append(websocket)

            # Clean up disconnected websockets
            for ws in disconnected:
                self.disconnect(ws, client_id)

    async def send_personal_message(self, message: str, websocket: WebSocket) -> None:
        """Send a personal message to a specific websocket"""
        try:
            await websocket.send_text(message)
        except Exception as e:
            logger.error(f"Failed to send personal message: {e}", exc_info=True)

    async def notify_job_update(self, job_id: str, data: dict[str, Any]) -> None:
        """Notify all subscribers about job update"""
        await self.broadcast_job_update(job_id, data)

    async def notify_execution_update(self, execution_id: str, data: dict[str, Any]) -> None:
        """Notify all subscribers about execution update"""
        await self.broadcast_execution_update(execution_id, data)

    async def broadcast_to_all_clients(self, data: dict[str, Any]) -> None:
        """Broadcast a message to all connected clients of the project it concerns (all, if it names none)."""
        project = self._orchestrator().message_project(data)
        message = json.dumps(data)
        disconnected_clients = []
        for client_id, websockets in self.active_connections.items():
            for websocket in websockets:
                if project is not None and socket_project(websocket) != project:
                    continue
                try:
                    await websocket.send_text(message)
                except Exception as e:
                    logger.error(f"Failed to send message to client {client_id}: {e}", exc_info=True)
                    disconnected_clients.append((client_id, websocket))

        # Clean up disconnected clients
        for client_id, websocket in disconnected_clients:
            self.disconnect(websocket, client_id)


# Global instance
manager = ConnectionManager()
