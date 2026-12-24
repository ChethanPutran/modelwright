// src/services/api.js
import axios from 'axios';
import { getToken, signalAuthRequired } from './auth.js';
import { getProjectId } from './project.js';
import { readSse } from './sse.js';
import { shareInflight } from './inflight.js';

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api/v1';

class APIService {
  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      headers: {
        'Content-Type': 'application/json',
      },
    });
    this.client.interceptors.request.use((config) => {
      const token = getToken();
      if (token) config.headers.Authorization = `Bearer ${token}`;
      config.headers['X-Project-Id'] = getProjectId();
      return config;
    });
    this.client.interceptors.response.use(
      (response) => response,
      (error) => {
        if (error.response?.status === 401) signalAuthRequired();
        return Promise.reject(error);
      },
    );
  }

  inflight = new Map();

  withUser(data = {}) {
    return { user_id: data.userId || data.user_id || 'system', ...data };
  }

  normalizePriority(priority = 'NORMAL') {
    const priorities = {
      CRITICAL: 0,
      HIGH: 1,
      NORMAL: 2,
      LOW: 3,
      BACKGROUND: 4,
    };
    return priorities[String(priority).toUpperCase()] ?? priority;
  }

  /**
   * POST and read the answer as server-sent events: onEvent(event, data) for each. Rejects with the server's error
   * body (like request()) when the answer is not a 2xx stream; the stream's own `error` event is passed to onEvent.
   * `options.method` 'GET' sends no body (data is then ignored); `options.signal` (an AbortSignal) ends the stream.
   */
  async stream(endpoint, data, onEvent, { method = 'POST', signal } = {}) {
    const headers = { 'X-Project-Id': getProjectId() };
    if (method !== 'GET') headers['Content-Type'] = 'application/json';
    const token = getToken();
    if (token) headers.Authorization = `Bearer ${token}`;
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      method, headers, signal, ...(method !== 'GET' && { body: JSON.stringify(data) }),
    });
    if (!response.ok) {
      if (response.status === 401) signalAuthRequired();
      const payload = await response.json().catch(() => ({ detail: response.statusText }));
      Object.defineProperty(payload, 'httpStatus', { value: response.status, configurable: true });
      throw payload;
    }
    await readSse(response, onEvent);
  }

  // Generic request handler. Reads (GET) asked for at the same moment, by the sidebar and the page for example, share one
  // call to the backend; everything else is sent as asked.
  request(endpoint, options = {}) {
    const method = String(options.method || 'GET').toUpperCase();
    if (method !== 'GET' || options.signal || options.responseType) return this.send(endpoint, options);
    const key = JSON.stringify([endpoint, options.params ?? null, getProjectId(), getToken()]);
    return shareInflight(this.inflight, key, () => this.send(endpoint, options));
  }

  async send(endpoint, options = {}) {
    try {
      const response = await this.client({
        url: endpoint,
        ...options,
      });
      return response.data;
    } catch (error) {
      console.error('API Error (%s):', endpoint, error.response?.data || error.message);
      const payload = error.response?.data || error;
      if (payload && typeof payload === 'object' && error.response) {
        // Non-enumerable, so it does not show up where the error body is printed.
        Object.defineProperty(payload, 'httpStatus', { value: error.response.status, configurable: true });
      }
      throw payload;
    }
  }

  // ============= Data Collection APIs =============
  createDataCollectionJob(data) {
    return this.request('/data-collection/add', {
      method: 'POST',
      data: this.withUser({
        config: {
          ...(data.source ? { source: data.source } : {}),
          topic: data.topic,
          limit: Number(data.limit || 100),
          ...(data.config || {}),
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  executeDataCollectionJob(jobId) {
    return this.request(`/data-collection/execute/${jobId}`, {
      method: 'POST'
    });
  }

  getDataCollectionStatus(jobId) {
    return this.request(`/data-collection/status/${jobId}`);
  }

  getDataCollectionProgress(jobId) {
    return this.request(`/data-collection/progress/${jobId}`);
  }

  cancelDataCollectionJob(jobId) {
    return this.request(`/data-collection/remove/${jobId}`, {
      method: 'POST'
    });
  }

  listDataCollectionJobs(params = {}) {
    return this.request('/data-collection/jobs', {
      params: {
        status: params.status,
        source: params.source,
        topic: params.topic,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  getDataCollectionStatistics(params = {}) {
    return this.request('/data-collection/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getDataSources() {
    return this.request('/data-collection/sources');
  }

  // ============= Preprocessing APIs =============
  createPreprocessingJob(data) {
    return this.request('/preprocessing/add', {
      method: 'POST',
      data: this.withUser({
        config: {
          ...(data.config || {}),
          input_path: data.inputPath || data.input_path || data.config?.input_path,
          output_path: data.outputPath || data.output_path || data.config?.output_path,
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  executePreprocessingJob(jobId) {
    return this.request(`/preprocessing/execute/${jobId}`, {
      method: 'POST'
    });
  }

  uploadAndPreprocess(file, config, autoExecute = true) {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('config', JSON.stringify(config));
    formData.append('auto_execute', autoExecute);
    
    return this.request('/preprocessing/upload', {
      method: 'POST',
      data: formData,
      headers: { 'Content-Type': 'multipart/form-data' }
    });
  }

  // ---- Datasets (uploads) ----

  uploadDataset(file, onProgress) {
    const formData = new FormData();
    formData.append('file', file);
    return this.request('/datasets/upload', {
      method: 'POST',
      data: formData,
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (e) => onProgress?.(e.total ? e.loaded / e.total : 0),
    });
  }

  listDatasets() {
    return this.request('/datasets');
  }

  // Files and the first records of an uploaded dataset (same shape as getArtifactDetails).
  getDatasetDetails(id) {
    return this.request(`/datasets/${encodeURIComponent(id)}/details`);
  }

  deleteDataset(id) {
    return this.request(`/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' });
  }

  getPreprocessingStatus(jobId) {
    return this.request(`/preprocessing/status/${jobId}`);
  }

  cancelPreprocessingJob(jobId) {
    return this.request(`/preprocessing/jobs/${jobId}`, {
      method: 'DELETE'
    });
  }

  listPreprocessingJobs(params = {}) {
    return this.request('/preprocessing/jobs', {
      params: {
        status: params.status,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  getPreprocessingStatistics(params = {}) {
    return this.request('/preprocessing/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getPreprocessingMetrics(jobId) {
    return this.request(`/preprocessing/metrics/${jobId}`);
  }

  getSupportedFormats() {
    return this.request('/preprocessing/supported-formats');
  }

  // ============= Tokenization APIs =============
  createTokenizerJob(data) {
    return this.request('/tokenization/add', {
      method: 'POST',
      data: this.withUser({
        config: {
          ...(data.config || {}),
          tokenizer_type: data.tokenizerType || data.tokenizer_type || data.config?.tokenizer_type,
          dataset_path: data.datasetPath || data.dataset_path || data.corpusPath || data.corpus_path || data.config?.corpus_path,
          vocab_size: Number(data.vocabSize || data.vocab_size || data.config?.vocab_size || 32000),
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  executeTokenizerJob(jobId) {
    return this.request(`/tokenization/execute/${jobId}`, {
      method: 'POST'
    });
  }

  encodeText(tokenizerPath, text, maxLength = null) {
    return this.request('/tokenization/encode', {
      method: 'POST',
      data: {
        tokenizer_path: tokenizerPath,
        text: text,
        max_length: maxLength
      }
    });
  }

  decodeTokens(tokenizerPath, tokenIds) {
    return this.request('/tokenization/decode', {
      method: 'POST',
      data: {
        tokenizer_path: tokenizerPath,
        token_ids: tokenIds
      }
    });
  }

  getTokenizerStatus(jobId) {
    return this.request(`/tokenization/status/${jobId}`);
  }

  cancelTokenizerJob(jobId) {
    return this.request(`/tokenization/jobs/${jobId}`, {
      method: 'DELETE'
    });
  }

  listTokenizerJobs(params = {}) {
    return this.request('/tokenization/jobs', {
      params: {
        status: params.status,
        tokenizer_type: params.tokenizerType,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  getTokenizerStatistics(params = {}) {
    return this.request('/tokenization/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getTokenizerTypes() {
    return this.request('/tokenization/types');
  }

  // ============= Training APIs =============
  createTrainingJob(data) {
    return this.request('/training/add', {
      method: 'POST',
      data: this.withUser({
        train_model_config: {
          model_type: data.modelType || data.model_type || data.config?.model_type,
          model_name: data.modelName || data.model_name || data.config?.model_name,
        },
        dataset_config: {
          dataset_path: data.datasetPath || data.dataset_path || data.config?.dataset_path,
          task_type: data.taskType || data.task_type || data.config?.task_type,
        },
        config: data.config || {},
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  createFinetuningJob(data) {
    return this.request('/finetuning/add', {
      method: 'POST',
      data: this.withUser({
        base_model_config: {
          model_type: data.modelType || data.model_type || data.config?.model_type || 'gpt',
          model_name: data.modelName || data.model_name || data.config?.model_name || '',
          // artifact ref (@stage:…) or a local path; empty = previous model step
          model_path: data.modelPath || data.config?.base_model || '',
        },
        dataset_config: {
          dataset_path: data.datasetPath || data.dataset_path || data.dataset || data.config?.dataset,
          task_type: data.taskType || data.task_type || data.task || data.config?.task,
        },
        config: {
          ...(data.config || {}),
          strategy_type: data.strategyType || data.strategy_type || data.config?.strategy_type || 'lora',
          task_type: data.taskType || data.task_type || data.task || data.config?.task,
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  createEvaluationJob(data) {
    return this.request('/evaluation/add', {
      method: 'POST',
      data: {
        config: {
          model_path: data.modelPath || '',
          dataset_path: data.datasetPath || '',
          additional_params: data.params || {},
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || [],
      },
    });
  }

  executeEvaluationJob(jobId) {
    return this.request(`/evaluation/execute/${jobId}`, { method: 'POST' });
  }

  getEvaluationStatus(jobId) {
    return this.request(`/evaluation/status/${jobId}`);
  }

  createBatchInferenceJob(data) {
    return this.request('/batch-inference/add', {
      method: 'POST',
      data: { config: data.config || {}, auto_execute: data.autoExecute !== false, tags: data.tags || [] },
    });
  }

  getBatchInferenceStatus(jobId) {
    return this.request(`/batch-inference/status/${jobId}`);
  }

  createModelGraphStepJob(data) {
    return this.request('/model-graph-steps/add', {
      method: 'POST',
      data: { config: data.config || {}, auto_execute: data.autoExecute !== false, tags: data.tags || [] },
    });
  }

  getModelGraphStepStatus(jobId) {
    return this.request(`/model-graph-steps/status/${jobId}`);
  }

  listModelContainers() {
    return this.request('/deployment/containers');
  }

  removeModelContainers(deploymentId, removeImage = false) {
    return this.request(`/deployment/containers/${deploymentId}`, {
      method: 'DELETE', params: { remove_image: removeImage },
    });
  }

  executeFinetuningJob(jobId) {
    return this.request(`/finetuning/execute/${jobId}`, {
      method: 'POST'
    });
  }

  getFinetuningStatus(jobId) {
    return this.request(`/finetuning/status/${jobId}`);
  }

  executeTrainingJob(jobId) {
    return this.request(`/training/execute/${jobId}`, {
      method: 'POST'
    });
  }

  getTrainingStatus(jobId) {
    return this.request(`/training/status/${jobId}`);
  }

  cancelTrainingJob(jobId) {
    return this.request(`/training/jobs/${jobId}`, {
      method: 'DELETE'
    });
  }

  listTrainingJobs(params = {}) {
    return this.request('/training/jobs', {
      params: {
        status: params.status,
        job_type: params.jobType,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  getTrainingStatistics(params = {}) {
    return this.request('/training/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getTrainingMetrics(jobId) {
    return this.request(`/training/metrics/${jobId}`);
  }

  getTrainingLogs(jobId, tail = 100) {
    return this.request(`/training/logs/${jobId}`, {
      params: { tail }
    });
  }

  getTrainingStrategies() {
    return this.request('/training/strategies');
  }

  getTrainingTasks() {
    return this.request('/training/tasks');
  }

  getTrainingConfigs() {
    return this.request('/training/configs');
  }

  // ============= Optimization APIs =============
  createOptimizationJob(data) {
    return this.request('/optimization/add', {
      method: 'POST',
      data: this.withUser({
        config: {
          ...(data.config || {}),
          input_model_path: data.modelPath || data.model_path || data.input_model_path || data.config?.model_path || data.config?.input_model_path,
          optimization_type: data.optimizationType || data.optimization_type || data.config?.optimization_type,
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  executeOptimizationJob(jobId) {
    return this.request(`/optimization/execute/${jobId}`, {
      method: 'POST'
    });
  }

  getOptimizationStatus(jobId) {
    return this.request(`/optimization/status/${jobId}`);
  }

  cancelOptimizationJob(jobId) {
    return this.request(`/optimization/jobs/${jobId}`, {
      method: 'DELETE'
    });
  }

  listOptimizationJobs(params = {}) {
    return this.request('/optimization/jobs', {
      params: {
        status: params.status,
        optimization_type: params.optimizationType,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  getOptimizationStatistics(params = {}) {
    return this.request('/optimization/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getOptimizationMetrics(jobId) {
    return this.request(`/optimization/metrics/${jobId}`);
  }

  getOptimizationTypes() {
    return this.request('/optimization/types');
  }

  // ============= Deployment APIs =============
  createDeploymentJob(data) {
    return this.request('/deployment/add', {
      method: 'POST',
      data: this.withUser({
        config: {
          ...(data.config || {}),
          model_path: data.modelPath || data.model_path || data.config?.model_path,
          serving_framework: data.servingFramework || data.serving_framework || data.config?.serving_framework,
          deployment_target: data.deploymentTarget || data.deployment_target || data.config?.deployment_target || 'local',
        },
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  executeDeploymentJob(jobId) {
    return this.request(`/deployment/execute/${jobId}`, {
      method: 'POST'
    });
  }

  getDeploymentStatus(jobId) {
    return this.request(`/deployment/status/${jobId}`);
  }

  cancelDeploymentJob(jobId) {
    return this.request(`/deployment/jobs/${jobId}`, {
      method: 'DELETE'
    });
  }

  listDeploymentJobs(params = {}) {
    return this.request('/deployment/jobs', {
      params: {
        status: params.status,
        serving_framework: params.servingFramework,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  listActiveDeployments() {
    return this.request('/deployment/active');
  }

  undeployModel(deploymentId) {
    return this.request(`/deployment/${deploymentId}`, {
      method: 'DELETE'
    });
  }

  getDeploymentStatistics(params = {}) {
    return this.request('/deployment/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getDeploymentTargets() {
    return this.request('/deployment/targets');
  }

  getServingFrameworks() {
    return this.request('/deployment/frameworks');
  }

  // ============= Pipeline APIs =============
  createPipelineJob(data) {
    return this.request('/pipelines/add', {
      method: 'POST',
      data: this.withUser({
        config: {
          pipeline_json: data.pipelineJson || data.pipeline_json || {},
        },
        priority: this.normalizePriority(data.priority),
        auto_execute: data.autoExecute !== false,
        tags: data.tags || []
      })
    });
  }

  executePipelineJob(jobId) {
    return this.request(`/pipelines/execute/${jobId}`, {
      method: 'POST'
    });
  }

  executePipelineDirectly(data) {
    return this.request('/pipelines/execute', {
      method: 'POST',
      data: this.withUser({
        config: {
          pipeline_json: data.pipelineJson || data.pipeline_json || {},
        },
        priority: this.normalizePriority(data.priority),
        auto_register: data.autoRegister !== false,
        ...(data.pipelineId ? { pipeline_id: data.pipelineId } : {}),
      })
    });
  }

  getPipelineStatus(jobId) {
    return this.request(`/pipelines/status/${jobId}`);
  }

  cancelPipelineJob(jobId) {
    return this.request(`/pipelines/jobs/${jobId}`, {
      method: 'DELETE'
    });
  }

  listPipelineJobs(params = {}) {
    return this.request('/pipelines/jobs', {
      params: {
        status: params.status,
        user_id: params.userId,
        limit: params.limit || 50,
        offset: params.offset || 0
      }
    });
  }

  getPipelineStatistics(params = {}) {
    return this.request('/pipelines/statistics', {
      params: {
        user_id: params.userId
      }
    });
  }

  getExecutionStatus(executionId) {
    return this.request(`/pipelines/executions/${executionId}/status`);
  }

  // Outputs of the current project's runs (datasets, tokenizers, models, reports, endpoints), newest first.
  listArtifacts(limit = 500) {
    return this.request('/pipelines/artifacts', { params: { limit } });
  }

  getArtifactDetails(uri) {
    return this.request('/pipelines/artifacts/details', { params: { uri } });
  }

  // The file itself, or a folder as a zip.
  downloadArtifact(uri) {
    return this.request('/pipelines/artifacts/download', { params: { uri }, responseType: 'blob' });
  }

  // What an artifact was made from and what was made from it (direction: both | up | down).
  getLineage(uri, direction = 'both') {
    const query = new URLSearchParams({ uri, direction });
    return this.request(`/pipelines/lineage?${query}`);
  }

  cancelExecution(executionId) {
    return this.request(`/pipelines/executions/${executionId}/stop`, { method: 'POST' });
  }

  // Stage catalog: fields, options and defaults for every pipeline stage.
  getStageCatalog() {
    return this.request('/pipelines/stages');
  }

  // ============= Model Studio APIs =============
  getModelComponents() {
    return this.request('/model-studio/components');
  }

  getModelTemplates() {
    return this.request('/model-studio/templates');
  }

  validateModelGraph(pkg, { dryRun = false, definition = null, target = null } = {}) {
    return this.request('/model-studio/validate', {
      method: 'POST',
      data: { package: pkg, dry_run: dryRun, definition, target },
    });
  }

  exportModelGraphProject(graphId, revision = null) {
    return this.request(`/model-graphs/${graphId}/export`, {
      params: revision ? { revision } : {},
      responseType: 'blob',
    });
  }

  generateModelCode(pkg) {
    return this.request('/model-studio/codegen', { method: 'POST', data: { package: pkg } });
  }

  listModelGraphs() {
    return this.request('/model-graphs');
  }

  createModelGraph(pkg) {
    return this.request('/model-graphs', { method: 'POST', data: { package: pkg } });
  }

  getModelGraph(graphId) {
    return this.request(`/model-graphs/${encodeURIComponent(graphId)}`);
  }

  /** `baseRevision`: the revision the package was edited from; the server answers 409 when it moved on (ISS-0240). */
  saveModelGraph(graphId, pkg, baseRevision = null) {
    return this.request(`/model-graphs/${encodeURIComponent(graphId)}`, {
      method: 'PUT',
      data: baseRevision ? { package: pkg, base_revision: baseRevision } : { package: pkg },
    });
  }

  deleteModelGraph(graphId, force = false) {
    return this.request(`/model-graphs/${encodeURIComponent(graphId)}`, { method: 'DELETE', params: force ? { force: true } : undefined });
  }

  getModelGraphRevisions(graphId) {
    return this.request(`/model-graphs/${encodeURIComponent(graphId)}/revisions`);
  }

  listAllJobs(limit = 100) {
    return this.request('/jobs', { params: { limit } });
  }

  // ---- pause / resume / stop ----
  controlExecution(executionId, action) {
    return this.request(`/pipelines/executions/${executionId}/${action}`, { method: 'POST' });
  }

  controlExecutionStep(executionId, nodeId, action) {
    return this.request(`/pipelines/executions/${executionId}/nodes/${nodeId}/${action}`, { method: 'POST' });
  }

  updateExecutionStepSettings(executionId, nodeId, settings) {
    return this.request(`/pipelines/executions/${executionId}/nodes/${nodeId}/settings`, {
      method: 'PATCH',
      data: { settings },
    });
  }

  controlJob(jobId, action) {
    return this.request(`/jobs/${jobId}/${action}`, { method: 'POST' });
  }

  controlScraper(jobId, scraperId, action) {
    return this.request(`/data-collection/jobs/${jobId}/scrapers/${scraperId}/${action}`, { method: 'POST' });
  }

  listExecutions(limit = 20) {
    return this.request('/pipelines/executions', { params: { limit } });
  }

  getExecutionLogs(executionId, nodeId = null, tail = 100) {
    const params = { tail };
    if (nodeId) params.node_id = nodeId;
    return this.request(`/pipelines/executions/${executionId}/logs`, { params });
  }

  getPipelineTemplates() {
    return this.request('/pipelines/templates');
  }

  getPipelineTemplate(templateName) {
    return this.request(`/pipelines/templates/${templateName}`);
  }

  instantiatePipelineTemplate(templateName, config = null) {
    return this.request(`/pipelines/templates/${templateName}/instantiate`, {
      method: 'POST',
      data: config || {}
    });
  }

  // Which step supplies each input of each step of a pipeline document {nodes, edges}.
  explainPipelineInputs(document) {
    return this.request('/pipelines/inputs', { method: 'POST', data: document });
  }

  validatePipeline(pipelineJson) {
    return this.request('/pipelines/validate', {
      method: 'POST',
      data: pipelineJson
    });
  }

  // ============= Settings APIs =============
  // The configuration that takes effect, by section and group, read-only (set in backend/.env). Admins only.
  getSettingsCatalog() {
    return this.request('/settings/catalog');
  }

  // Change the settings the catalog marks editable ({ KEY: value }); answers with the updated catalog. Admins only.
  updateRuntimeSettings(values) {
    return this.request('/settings/runtime', { method: 'PATCH', data: values });
  }

  getSettings() {
    return this.request('/settings/');
  }

  saveSettings(settings) {
    return this.request('/settings/', {
      method: 'POST',
      data: {
        settings}
    });
  }

  resetSettings() {
    return this.request('/settings/reset', {
      method: 'POST'
    });
  }

  exportSettings() {
    return this.request('/settings/export');
  }

  // `settings`: an exported file ({ settings, exported_at, version }) or the settings object itself.
  importSettings(settings) {
    return this.request('/settings/import', {
      method: 'POST',
      data: { settings }
    });
  }

  getBackups() {
    return this.request('/settings/backups');
  }

  createBackup() {
    return this.request('/settings/backups', {
      method: 'POST'
    });
  }

  restoreBackup(backupId) {
    return this.request(`/settings/backups/${backupId}/restore`, {
      method: 'POST'
    });
  }

  deleteBackup(backupId) {
    return this.request(`/settings/backups/${backupId}`, {
      method: 'DELETE'
    });
  }

  getEnvironmentVariables() {
    return this.request('/settings/env');
  }



  // =========================== General routes ===========================
  getTaskCategories() {
    return this.request('/tasks/categories');
  }
  getTaskCatergories() {
    return this.getTaskCategories();
  }
  getTasksByCategory(category) {
    return this.request(`/tasks/${category}`);
  }
  getTaskDatasets(taskId) {
    return this.request(`/tasks/datasets/${taskId}`);
  }
  getTaskModels(taskId) {
    return this.request(`/tasks/models/${taskId}`);
  }
  getUserInfo() {
    return this.request('/user/info');
  }

  getSystemStatus() {
    return this.request('/system/status');
  }

  getSystemMetrics() {
    return this.request('/system/metrics');
  }

  getLogs(tail = 100) {
    return this.request('/system/logs', {
      params: { tail }
    });
  }
  getAvailableResources() {
    return this.request('/system/resources');
  }
  getResourceUsage() {
    return this.request('/system/resource-usage');
  }

  // Access: sign-in configuration, the current user, users and API tokens (ISS-0001)
  getAuthConfig() {
    return this.request('/auth/config');
  }
  // Sidebar item counts and the workspace status line (planned, d21).
  getSidebarSummary() {
    return this.request('/workspace/sidebar');
  }

  // What each screen shows when the project has nothing in it: title, help, buttons, CLI hint (planned, d21).
  getEmptyStates() {
    return this.request('/workspace/empty-states');
  }

  // What the caller may do in the open project (ISS-0231); see services/permissions.js.
  getCapabilities() {
    return this.request('/auth/capabilities');
  }
  getMe() {
    return this.request('/auth/me');
  }
  /** Edit your own display name and/or email. */
  updateMyProfile(body) {
    return this.request('/auth/me', { method: 'PATCH', data: body });
  }
  listApiTokens(allUsers = false) {
    return this.request('/auth/tokens', { params: { all_users: allUsers } });
  }
  createApiToken(body) {
    return this.request('/auth/tokens', { method: 'POST', data: body });
  }
  revokeApiToken(tokenId) {
    return this.request(`/auth/tokens/${encodeURIComponent(tokenId)}`, { method: 'DELETE' });
  }
  listUsers() {
    return this.request('/auth/users');
  }
  createUser(body) {
    return this.request('/auth/users', { method: 'POST', data: body });
  }
  updateUser(userId, body) {
    return this.request(`/auth/users/${encodeURIComponent(userId)}`, { method: 'PATCH', data: body });
  }

  deleteUser(userId) {
    return this.request(`/auth/users/${encodeURIComponent(userId)}`, { method: 'DELETE' });
  }

  // Projects (ISS-0045): runs, graphs and datasets belong to the project sent as X-Project-Id
  // `{ include: 'stats' }` asks for each project's runs, artifacts, last change and last run (ProjectStats).
  listProjects(params) {
    return this.request('/projects', params ? { params } : {});
  }
  // Ways to start a new project: label, description, icon key, the page it opens on and an optional builder stage.
  listProjectTemplates() {
    return this.request('/projects/templates');
  }
  createProject(body) {
    return this.request('/projects', { method: 'POST', data: body });
  }
  updateProject(projectId, body) {
    return this.request(`/projects/${encodeURIComponent(projectId)}`, { method: 'PATCH', data: body });
  }
  deleteProject(projectId) {
    return this.request(`/projects/${encodeURIComponent(projectId)}`, { method: 'DELETE' });
  }
  listProjectMembers(projectId) {
    return this.request(`/projects/${encodeURIComponent(projectId)}/members`);
  }
  listProjectCandidates(projectId) {
    return this.request(`/projects/${encodeURIComponent(projectId)}/candidates`);
  }
  setProjectMember(projectId, userId, role) {
    return this.request(`/projects/${encodeURIComponent(projectId)}/members/${encodeURIComponent(userId)}`, {
      method: 'PUT', data: { role },
    });
  }
  removeProjectMember(projectId, userId) {
    return this.request(`/projects/${encodeURIComponent(projectId)}/members/${encodeURIComponent(userId)}`, {
      method: 'DELETE',
    });
  }
}

export const apiService = new APIService();
