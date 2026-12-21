import { useState, useCallback, useEffect } from 'react';
import { apiService } from '../services/api';
import { useWebSocketContext } from '../context/useWebSocketContext';
import { usePersistentState } from './usePersistentState';
import { errorText } from '../utils/plannedAction';

const EXECUTE_METHOD = {
  data_collection: 'executeDataCollectionJob',
  preprocessing: 'executePreprocessingJob',
  tokenization: 'executeTokenizerJob',
  training: 'executeTrainingJob',
  finetuning: 'executeFinetuningJob',
  evaluation: 'executeEvaluationJob',
  optimization: 'executeOptimizationJob',
  deployment: 'executeDeploymentJob',
};

export const usePipelineExecution = (pipeline, setPipeline) => {
  const { subscribeToExecution } = useWebSocketContext();

  const [isRunning, setIsRunning] = useState(false);
  // Remembered across refreshes so the live monitor reattaches.
  const [executionId, setExecutionId] = usePersistentState(
    'execution.id', null, (v) => v === null || typeof v === 'string'
  );
  const [currentJobId, setCurrentJobId] = useState(null);
  const [executionLogs, setExecutionLogs] = useState([]);

  useEffect(() => {
    if (executionId) subscribeToExecution(executionId);
  }, [executionId, subscribeToExecution]);

  const log = useCallback((level, message, timestamp = Date.now()) => {
    setExecutionLogs((prev) => [
      ...prev,
      { timestamp: new Date(timestamp), level, message },
    ]);
  }, []);

  const clearLogs = useCallback(() => setExecutionLogs([]), []);

  // Called by WebSocket 'execution_update'
  const updatePipelineStatus = useCallback(
  (data) => {
    if (!data) return;

    const targetJobId = data.job_id ? String(data.job_id) : null;
    const targetNodeId = data.node_id ? String(data.node_id) : null;

    const matchesStage = (stage) => {
      if (targetJobId && stage.jobId) {
        return String(stage.jobId) === targetJobId;
      }
      if (targetNodeId) {
        return String(stage.id) === targetNodeId;
      }
      return false;
    };

    if (data.node_status || data.pipeline_status) {
      setPipeline((prev) =>
        prev.map((stage) => {
          if (!matchesStage(stage)) return stage;
          return {
            ...stage,
            status:
              data.node_status === 'completed'
                ? 'completed'
                : data.node_status === 'running'
                ? 'running'
                : data.node_status === 'failed'
                ? 'failed'
                : stage.status,
            progress:
              data.progress !== undefined ? data.progress : stage.progress,
            result: data.result ?? stage.result,
            error:
              data.node_status === 'failed'
                ? data.error || stage.error
                : null,
          };
        })
      );
    }

    if (data.message) {
      log(data.level || 'info', data.message, data.timestamp);
    }
  },
  [setPipeline, log]
);

  /* ------------------------------------------------------------------ */
  /* Shared: execute one stage's job                                     */
  /* ------------------------------------------------------------------ */

  const executeStageJob = useCallback(
    async (stage) => {
      const method = EXECUTE_METHOD[stage.type];
      if (!method) throw new Error(`No executor for stage type ${stage.type}`);
      if (!stage.jobId) throw new Error(`Stage ${stage.name} has no jobId`);

      // Optimistically mark running so canRunStage gates correctly
      // even before the WebSocket event arrives.
      setPipeline((prev) =>
        prev.map((s) =>
          s.id === stage.id
            ? { ...s, status: 'running', progress: 0, error: null }
            : s
        )
      );

      const result = await apiService[method](stage.jobId);
      const execId = result?.execution_id ?? null;

      if (execId) {
        setExecutionId(execId);
        setCurrentJobId(stage.jobId);
        subscribeToExecution(execId);  
      }

      return { execId, raw: result };
    },
    [setPipeline, subscribeToExecution, setExecutionId]
  );


  /* ------------------------------------------------------------------ */
  /* Run the entire pipeline                                             */
  /* ------------------------------------------------------------------ */
  
  const run = useCallback(async () => {
    if (!pipeline.length) return { ok: false, reason: 'empty' };

    setIsRunning(true);
    clearLogs();

    try {
      // Run the whole pipeline once. Each node carries its stage's job_id, so
      // the backend executes the registered jobs in dependency order; starting
      // them individually here as well would run every stage twice.
      const pipelineJson = {
        nodes: pipeline.map((s) => ({
          id: s.id,
          type: s.type,
          name: s.name,
          config: s.config,
          job_id: s.jobId,
        })),
        edges: pipeline.slice(1).map((_, i) => ({
          source: pipeline[i].id,
          target: pipeline[i + 1].id,
        })),
      };

      // A pipeline copied from a saved one (every stage carries its id) is recorded as a run of it.
      const definitionIds = new Set(pipeline.map((s) => s.definitionId || null));
      const pipelineId = definitionIds.size === 1 ? [...definitionIds][0] : null;

      const result = await apiService.executePipelineDirectly({
        pipelineJson,
        pipelineId,
        priority: 'HIGH',
      });

      const execId = result?.execution_id ?? null;
      if (execId) {
        setExecutionId(execId);
        subscribeToExecution(execId);
      }
      log('info', `Pipeline execution started${execId ? `: ${execId}` : ''}`);

      return { ok: true, executionId: execId };
    } catch (err) {
      // The API client throws the response body ({ detail }), not an Error: read the reason from it.
      const reason = errorText(err);
      log('error', `Execution failed: ${reason}`);
      return { ok: false, reason };
    } finally {
      setIsRunning(false);
    }
  }, [pipeline, subscribeToExecution, log, clearLogs, setExecutionId]);

    /* ------------------------------------------------------------------ */
  /* Run a single stage — the new entry point                            */
  /* ------------------------------------------------------------------ */

  const runStage = useCallback(
    async (stageId) => {
      const stage = pipeline.find((s) => s.id === stageId);
      if (!stage) {
        return { ok: false, reason: 'Stage not found' };
      }

      log('info', `Running stage ${stage.name}...`);

      try {
        const { execId } = await executeStageJob(stage);
        log(
          'info',
          execId
            ? `${stage.name} started: ${execId}`
            : `${stage.name} queued`
        );
        return { ok: true, executionId: execId };
      } catch (err) {
        const reason = errorText(err);
        log('error', `Stage ${stage.name} failed: ${reason}`);
        setPipeline((prev) =>
          prev.map((s) =>
            s.id === stageId
              ? { ...s, status: 'failed', error: reason }
              : s
          )
        );
        return { ok: false, reason };
      }
    },
    [pipeline, executeStageJob, setPipeline, log]
  );

  return {
   isRunning,
    executionId,
    currentJobId,
    executionLogs,
    run,
    runStage,
    clearLogs,
    updatePipelineStatus,
    log,
  };
};