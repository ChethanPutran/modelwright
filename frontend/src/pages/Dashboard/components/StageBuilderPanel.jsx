import { useState, useCallback, useMemo } from 'react';
import { Alert, Box, Button, Typography } from '@mui/material';
import { Add as AddIcon, ArrowBack as BackIcon } from '@mui/icons-material';
import StageConfig from './StageConfig';
import { STAGE_DEFINITIONS } from '../../../constants/pipelineStages';
import { JOB_CREATORS } from '../../../utils/jobCreators';
import {
  getAvailableArtifacts,
  sanitizeOutputName,
} from '../../../utils/artifacts';
import {
  validateStageConfig,
  mergeStageDefaults,
} from '../../../utils/stageConfig';
import { usePipelineDependencies } from '../../../hooks/usePipelineDependencies';
import useApiData from '../../../hooks/useApiData';
import { apiService } from '../../../services/api';
import { dataPipelineIdOf, uploadedDatasetOf } from '../../../utils/dataInput';



/* ------------------------------------------------------------------ */
/* Output-name helpers                                                */
/* ------------------------------------------------------------------ */

/**
 * Ensure `config.__output_names` has an entry for every `produces` entry
 * on the stage. Missing ones get a name based on the kind, suffixed with
 * _1, _2 … until unique against `usedNames`.
 *
 * Returns { config, names, errors }.
 */
const ensureOutputNames = (stageDef, config, usedNames) => {
  const produces = stageDef.produces || [];
  const existing = { ...(config.__output_names || {}) };
  const errors = {};

  // Reserve names already in use elsewhere, excluding this stage's own
  // previously-chosen names (in case the user edited them).
  const taken = new Set(usedNames);
  Object.values(existing).forEach((n) => taken.delete(n));

  produces.forEach((prod) => {
    let name = sanitizeOutputName(existing[prod.kind]);

    // Fall back to the kind if the user cleared the field
    if (!name) name = sanitizeOutputName(prod.kind);

    // Uniqueness: append _1, _2, … while taken
    let candidate = name;
    let i = 1;
    while (taken.has(candidate)) {
      candidate = `${name}_${i++}`;
    }
    taken.add(candidate);
    existing[prod.kind] = candidate;
  });

  // Post-condition: names must be non-empty (they can't be after the
  // fallback above) and unique within the stage.
  const seen = new Set();
  produces.forEach((prod) => {
    const n = existing[prod.kind];
    if (!n) {
      errors[prod.kind] = 'Output name is required';
    } else if (seen.has(n)) {
      errors[prod.kind] = `Duplicate output name "${n}"`;
    } else {
      seen.add(n);
    }
  });

  return {
    config: { ...config, __output_names: existing },
    errors,
  };
};

/** Names already used by stages currently in the pipeline. */
const collectUsedOutputNames = (pipeline) =>
  getAvailableArtifacts(pipeline).map((a) => a.outputName);

/* ------------------------------------------------------------------ */
/* Component                                                          */
/* ------------------------------------------------------------------ */

// The add-stage form, shown in the builder's inspector when a palette row is picked: the stage's catalog form and
// "Add to Pipeline", which registers the stage's job and appends it to the pipeline.
export const StageBuilderPanel = ({
  type,
  initialConfig = null,
  pipeline = [],
  onAdd,
  onCancel,
  isRunning,
  notify,
  registerJob = true,   // false for a saved pipeline: its document is run as saved, no job is made here
}) => {
  const selectedType = type;
  const [currentConfig, setCurrentConfig] = useState(() => (initialConfig ? { ...initialConfig } : {}));
  const [validationErrors, setValidationErrors] = useState({});
  const [loading, setLoading] = useState(false);

  const { canAdd, describeMissing } = usePipelineDependencies(pipeline);

  const stageDef = STAGE_DEFINITIONS.find((s) => s.id === selectedType);

  // Column settings (target, time) choose from the columns of the data the step reads: an uploaded dataset picked
  // here (GET /datasets/{id}/columns), or the dataset a Data pipeline step writes (GET /data-pipelines/{id}/output-columns).
  const uploaded = useApiData(() => apiService.listDatasets(), 'stage-form-datasets');
  const datasets = useMemo(
    () => (Array.isArray(uploaded.data) ? uploaded.data.filter((d) => d.kind !== 'folder' && d.kind !== 'file') : []),
    [uploaded.data],
  );
  const sourcePipelineId = dataPipelineIdOf(pipeline, currentConfig);
  const sourceDataset = uploadedDatasetOf(datasets, currentConfig);
  const columnsUrl = sourcePipelineId
    ? `/data-pipelines/${encodeURIComponent(sourcePipelineId)}/output-columns`
    : sourceDataset ? `/datasets/${encodeURIComponent(sourceDataset.id)}/columns` : null;
  const sourceColumns = useApiData(() => (columnsUrl ? apiService.request(columnsUrl) : null), columnsUrl ? `stage-columns|${columnsUrl}` : null);
  const inputColumns = {
    columns: columnsUrl ? sourceColumns.data?.columns || [] : [],
    message: columnsUrl ? sourceColumns.data?.message || sourceColumns.error : null,
  };

  const artifacts = useMemo(
    () => getAvailableArtifacts(pipeline),
    [pipeline]
  );

  const handleAdd = useCallback(async () => {
    if (!stageDef) {
      notify('Please select a stage type', 'warning');
      return;
    }

    /* 1. Prerequisite-stage gate */
    const gate = canAdd(selectedType, currentConfig);
    if (!gate.ok) {
      notify(
        `Cannot add ${stageDef.name}. Needs ${describeMissing(gate.missing)}.`,
        'error'
      );
      return;
    }

    /* 2. Auto-fill missing output names, resolve collisions */
    const usedNames = collectUsedOutputNames(pipeline);
    const { config: namedConfig, errors: nameErrors } = ensureOutputNames(
      stageDef,
      currentConfig,
      usedNames
    );

    if (Object.keys(nameErrors).length > 0) {
      notify(
        `Please fix output names: ${Object.values(nameErrors).join(', ')}`,
        'error'
      );
      return;
    }

    /* 3. Required artifact inputs (unrelated to output names) */
    const allFields = [
      ...(stageDef.fields || []),
      ...(stageDef.advancedFields || []),
    ];
    const missingArtifact = allFields.find(
      (f) => f.type === 'artifact' && f.required && !namedConfig[f.key]
    );
    if (missingArtifact) {
      notify(
        `Please select "${missingArtifact.label}" — it must come from an upstream stage.`,
        'error'
      );
      return;
    }

    /* 4. Generic validation + defaults */
    const mergedConfig = mergeStageDefaults(stageDef, namedConfig);
    const errors = validateStageConfig(stageDef, mergedConfig);

    if (Object.keys(errors).length) {
      setValidationErrors(errors);
      notify(`Please fix: ${Object.values(errors).join(', ')}`, 'error');
      return;
    }

    /* 5. Create job, add stage */
    setLoading(true);
    try {
      const creator = registerJob ? JOB_CREATORS[selectedType] : null;
      const jobResult = creator ? await creator(mergedConfig) : null;

      onAdd({
        id: `${selectedType}-${Date.now()}`,
        type: selectedType,
        name: stageDef.name,
        description: `${stageDef.name} stage`,
        config: mergedConfig,
        color: stageDef.color,
        status: 'pending',
        progress: 0,
        createdAt: new Date().toISOString(),
        jobId: jobResult?.job_id,
      });

      setCurrentConfig({});
      setValidationErrors({});
      notify(`${stageDef.name} added to pipeline`, 'success');
      onCancel?.();
    } catch (err) {
      console.error('Failed to create stage job:', err);
      notify(`Failed to create ${stageDef.name} job: ${err.message}`, 'error');
    } finally {
      setLoading(false);
    }
  }, [
    stageDef,
    currentConfig,
    selectedType,
    pipeline,
    canAdd,
    describeMissing,
    onAdd,
    onCancel,
    notify,
  ]);

  if (!stageDef) return null;
  const gate = canAdd(selectedType, currentConfig);
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography component="h2" sx={{ fontSize: 15, fontWeight: 700, lineHeight: 'normal', flexGrow: 1 }}>{`Add ${stageDef.name}`}</Typography>
        <Button size="small" startIcon={<BackIcon />} onClick={onCancel}>Back</Button>
      </Box>
      {!gate.ok && (
        <Alert severity="info" sx={{ fontSize: 12 }}>{`Needs ${describeMissing(gate.missing)} upstream: add that stage first.`}</Alert>
      )}
      <StageConfig
        stage={stageDef}
        config={currentConfig}
        errors={validationErrors}
        artifacts={artifacts}
        inputColumns={inputColumns}
        datasets={datasets}
        onConfigChange={(next) => setCurrentConfig(next)}
      />
      <Button
        fullWidth
        variant="contained"
        startIcon={<AddIcon />}
        onClick={handleAdd}
        disabled={isRunning || loading || !gate.ok}
      >
        {loading ? 'Creating...' : 'Add to Pipeline'}
      </Button>
    </Box>
  );
};
