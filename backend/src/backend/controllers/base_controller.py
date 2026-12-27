"""Shared controller logic: register, execute, inspect and remove orchestrator jobs."""

import logging
from typing import Any, ClassVar
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from backend.common.enums import JobPriority
from backend.common.job_models import BaseJob
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)

# Job states that are not final: the run store may know better (``_reconcile_with_run``).
UNSETTLED = ("pending", "queued", "retrying", "running")


class BaseController:
    """Base controller with common functionality.

    Each subclass adds an ``add_job(*, config, ...)`` taking its own stage config. It is not declared here: the
    signatures differ per stage (training also takes model and dataset configs), and every caller uses a concrete
    controller.
    """

    # The job type this controller's /jobs and /statistics routes cover; None = every type.
    JOB_TYPE: ClassVar[str | None] = None
    
    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        self.orchestrator = orchestrator
    
    async def register(
        self, job: BaseJob, metadata: dict[str, Any], auto_execute: bool = True, message: str | None = None
    ) -> dict[str, Any]:
        """Register controller routes - to be implemented by subclasses if needed"""
        res: dict[str, Any] = {
                "job_id": str(job.job_id),
                "status": "created",
                "message": message,
                "tags": list(job.tags) or None,
                "user_id": job.user_id,
            }

        # Register job with orchestrator
        self.orchestrator.register_job(job, metadata)

            # Auto-execute if requested
        if auto_execute and res.get("job_id"):
            job_id = res["job_id"]
            execution_result = await self.execute_job(job_id)
            res["execution_id"] = str(execution_result.get("execution_id"))
            res["execution_status"] = "started"
            
        return res
    
    def _get_job(self, job_id: UUID) -> BaseJob | None:
        """Get a job by ID"""
        return self.orchestrator.get_job(job_id)
    

    async def execute_job(self, job_id: str) -> dict[str, Any]:
        """
        Execute a registered job.
        Returns a payload that satisfies ExecutionStatusResponse.
        """
        try:
            job_uuid = UUID(job_id)
        except ValueError:
            return {"status": "error", "error": "Invalid job ID"}

        job = self._get_job(job_uuid)
        if not job:
            return {"status": "error", "error": "Job not found"}

        try:
            execution_result = await self.orchestrator.execute_job(job.job_id)
        except Exception as e:
            logger.exception("orchestrator.execute_job failed for %s", job_id)
            return {
                "job_id": str(job_uuid),
                "execution_id": None,
                "status": "error",
                "error": str(e),
            }

        # Normalize whatever the orchestrator returned. The critical line:
        # `execution_id` may be None — never `str(...)` it, or you get 'None'.
        exec_id = execution_result.get("execution_id")
        if exec_id in (None, "", "None", "null"):
            exec_id = None

        if execution_result.get("status") == "error" or execution_result.get("error"):
            return {
                "job_id": str(job_uuid),
                "execution_id": exec_id,
                "status": "error",
                "error": execution_result.get("error", "Execution failed"),
            }

        return {
            "job_id": str(job_uuid),
            "execution_id": exec_id,
            "status": execution_result.get("status", "started"),
            "message": "Job execution started successfully",
        }

    async def execute_pipeline(self, user_id: str, priority: JobPriority) -> dict[str, Any]:
        """
        Execute a pipeline with given configuration
        
        Args:
            config: Pipeline configuration dictionary
            user_id: User ID for tracking
            priority: Execution priority (1-10)
            auto_register: Whether to automatically register the pipeline as a job
            
        Returns:
            Execution result information
        """
        try:
            execution_result = await self.orchestrator.execute_current_pipeline(user_id, priority)
            
            pipeline_id = execution_result.get("pipeline_id")
            return {
                "execution_id": str(execution_result.get("execution_id", "")),
                "job_id": str(pipeline_id) if pipeline_id else None,
                "status": execution_result.get("status", "started"),
                "message": "Pipeline execution started successfully",
                "progress": 0,
                "optimization": execution_result.get("optimization"),
                "execution_plan": execution_result.get("execution_plan"),
                "generated_code_path": execution_result.get("generated_code_path"),
            }
            
        except Exception as e:
            logger.error(f"Failed to execute pipeline: {e}", exc_info=True)
            return {"error": "Failed to execute pipeline"}
        
    async def get_job_status(self, job_id: str) -> dict[str, Any] | None:
        data = await self._live_job_status(job_id)
        return await self._reconcile_with_run(job_id, data)

    async def _live_job_status(self, job_id: str) -> dict[str, Any] | None:
        """
        Get status of a data collection job
        
        Args:
            job_id: Job ID
        
        Returns:
            Job status information
        """
        try:
            job_uuid = UUID(job_id)
            job = self._get_job(job_uuid)
            
            if not job:
                # Try to get from orchestrator
                job = self.orchestrator.get_job(job_uuid)
                if not job:
                    return None
            
            # Get execution status if execution exists
            execution_status = None
            if job.execution_id:
                execution_status = await self.orchestrator.get_execution_status(job.execution_id)
            
            return {
                # JSON mode: UUIDs, datetimes and enums as strings, which is
                # what JobStatusResponse declares.
                **self.orchestrator.redact_job(job.execution_id, job.model_dump(mode="json")),
                "execution_details": execution_status
            }
            
        except ValueError:
            logger.error(f"Invalid job ID: {job_id}")
            return None
        except Exception as e:
            logger.error(f"Failed to get job status: {e}", exc_info=True)
            return None

    async def _reconcile_with_run(self, job_id: str, data: dict[str, Any] | None) -> dict[str, Any] | None:
        """A job that fails before its handler runs (input resolution) never leaves ``pending`` in memory, or is
        evicted; the run store's step knows how it ended (ISS-0261)."""
        if data is not None and str(data.get("status")) not in UNSETTLED:
            return data
        store = getattr(self.orchestrator, "run_store", None)
        if store is None:
            return data
        try:
            steps = await store.steps(None, None, job_id=job_id, limit=1)
        except SQLAlchemyError as exc:
            logger.warning("Could not read the run step of job %s: %s", job_id, exc)
            return data
        step = steps[0] if steps else None
        if step is None or str(step.get("status")) not in ("failed", "cancelled"):
            return data
        settled = {"status": str(step["status"]), "error": step.get("error"), "message": step.get("error")}
        if data is not None:
            return {**data, **settled}
        return {
            "job_id": job_id,
            "job_type": step.get("type"),
            "execution_id": step.get("execution_id"),
            "node_id": step.get("node_id"),
            "progress": step.get("progress"),
            **settled,
        }

    async def get_execution_status(self, execution_id: str) -> dict[str, Any]:
        """
        Get status of a specific execution
        
        Args:
            execution_id: Execution ID
        
        Returns:
            Execution status information
        """
        try:
            execution_uuid = UUID(execution_id)
            status = await self.orchestrator.get_execution_status(execution_uuid)
            if not status:
                return {"error": "Execution not found"}
            return status
        except ValueError:
            logger.error(f"Invalid execution ID: {execution_id}")
            return {"error": "Invalid execution ID"}
        except Exception as e:
            logger.error(f"Failed to get execution status: {e}", exc_info=True)
            return {"error": "Failed to get execution status"}
        
    async def cancel_execution(self, execution_id: str) -> dict[str, Any]:
        """
        Cancel a running execution
        
        Args:
            execution_id: Execution ID to cancel
        
        Returns:
            True if cancelled successfully
        """
        try:
            execution_uuid = UUID(execution_id)
            await self.orchestrator.cancel_execution(execution_uuid)
            return {
                "execution_id": execution_id,
                "message": "Execution cancelled successfully",
                "status": "cancelled"
            }
        except Exception as e:
            logger.error(f"Failed to cancel execution {execution_id}: {e}", exc_info=True)
            return {
                "error": "Failed to cancel execution"
            }
        
    async def remove_job(self, job_id: str) -> dict[str, Any]:
        """
        Remove a running data collection job
        
        Args:
            job_id: Job ID
        
        Returns:
            True if removed successfully
        """
        try:
            job_uuid = UUID(job_id)
            job = self._get_job(job_uuid)
            await self.orchestrator.remove_job(job_uuid)
            return {
                "job_id": job_id,
                "message": "Job removed successfully",
                "status": "removed",
                "job_type": job.job_type.value if job else "unknown"

            }
        except Exception:
            logger.error(f"Invalid job ID: {job_id}", exc_info=True)
            return {
                "error": "Invalid job ID"   
            }

    async def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        """Stop a job's run and mark it removed (the per-stage ``DELETE /jobs/{id}`` routes, ISS-0051).

        Returns the same dict as ``remove_job``, or None when the id is not a known job."""
        try:
            job_uuid = UUID(job_id)
        except ValueError:
            return None
        if self._get_job(job_uuid) is None:
            return None
        return await self.remove_job(job_id)

    async def list_jobs(
        self,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
        user_id: str | None = None,
        job_type: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """This stage's jobs (``JOB_TYPE``, or ``job_type`` when given; all jobs when both are None), newest first.

        ``total`` counts every matching job, not just this page (ISS-0053)."""
        listing = self.orchestrator.list_jobs(
            job_type=job_type or self.JOB_TYPE,
            status=status,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )
        jobs_list: list[BaseJob] = listing.get("jobs", [])
        return {
            "total": listing.get("total", len(jobs_list)),
            "limit": limit,
            "offset": offset,
            "jobs": [job.model_dump() for job in jobs_list],
            "status": "success",
            "message": "Jobs retrieved successfully",
            "error": None,
            "tags": [],
        }
    
    async def get_statistics(self, user_id: str | None = None) -> dict[str, Any]:
        """
        Get statistics about data collection jobs
        
        Args:
            user_id: Filter by user ID
        
        Returns:
            Statistics dictionary
        """
        orchestrator_jobs = await self.orchestrator.get_statistics(
            job_type=self.JOB_TYPE,
            user_id=user_id
        )
        return orchestrator_jobs
    
    def _update_job(self, job_id: UUID, **kwargs: Any) -> bool:
        """Update job attributes"""
        status = self.orchestrator.update_job(job_id, **kwargs)
        if status:
            logger.debug(f"Job {job_id} updated")
        else:
            logger.warning(f"Failed to update job {job_id} with {kwargs}")
        return status
    
   
