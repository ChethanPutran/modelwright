import { STAGE_DEFINITIONS } from '../constants/pipelineStages';
import {
  parseArtifact,
  getAvailableArtifacts,
} from './artifacts';

/* ------------------------------------------------------------------ */
/* Re-export artifact helpers so consumers have one import point      */
/* ------------------------------------------------------------------ */

export {
  parseArtifact,
  serializeArtifact,
  isArtifactRef,
  getAvailableArtifacts,
  getArtifactKinds,
  describeArtifact,
} from './artifacts';

/* ------------------------------------------------------------------ */
/* Kind-level helpers (stage dependency graph)                        */
/* ------------------------------------------------------------------ */

// What a stage needs and makes, from the backend stage catalog: requires = artifact kinds some earlier stage must
// produce; produces = [{kind, label}].
const stageIo = (stageType) => {
  const def = STAGE_DEFINITIONS.find((d) => d.id === stageType);
  return def && { requires: def.requires || [], produces: (def.produces || []).map((p) => p.kind) };
};

const kindLabel = (kind) => {
  for (const def of STAGE_DEFINITIONS) {
    const prod = (def.produces || []).find((p) => p.kind === kind);
    if (prod?.label) return prod.label.toLowerCase();
  }
  return kind.replace(/_/g, ' ');
};

/**
 * Set of artifact *kinds* produced by any stage in the pipeline.
 *   { 'raw_data', 'clean_data', 'model', ... }
 *
 * Distinct from `getAvailableArtifacts`, which returns concrete instances
 * (stageId + outputKey + …).
 */
export const getAvailableKinds = (pipeline = []) => {
  const kinds = new Set();
  pipeline.forEach((stage) => {
    const io = stageIo(stage.type);
    if (!io) return;
    io.produces.forEach((k) => kinds.add(k));
  });
  return kinds;
};

/**
 * Artifact kinds required by `stageType` but not produced by any
 * stage in `pipeline`.
 */
export const getMissingRequirements = (stageType, pipeline = []) => {
  const io = stageIo(stageType);
  if (!io) return [];
  const available = getAvailableKinds(pipeline);
  return io.requires.filter((req) => !available.has(req));
};

/** { ok: boolean, missing: string[] } */
// `config` is the settings of the stage being added: an input it already names (an uploaded dataset) supplies a kind.
export const canAddStage = (stageType, pipeline = [], config = null) => {
  const missing = getMissingRequirements(stageType, pipeline)
    .filter((kind) => !(config && suppliedByConfig({ type: stageType, config }, kind)));
  return { ok: missing.length === 0, missing };
};

/** "raw data and a trained model" */
export const describeMissing = (missing = []) =>
  missing
    .map(kindLabel)
    .join(' and ');

/* ------------------------------------------------------------------ */
/* Validation over an existing pipeline                               */
/* ------------------------------------------------------------------ */

/**
 * Stages whose required artifacts aren't produced *somewhere upstream*.
 * Walks the pipeline left-to-right, accumulating produced kinds.
 */
/** Whether the stage's own settings give an artifact of `kind` (a set input field that accepts it). */
const suppliedByConfig = (stage, kind) => {
  const def = STAGE_DEFINITIONS.find((d) => d.id === stage.type);
  const fields = [...(def?.fields || []), ...(def?.advancedFields || [])];
  return fields.some((f) => (f.accept || []).includes(kind) && stage.config?.[f.key] != null && stage.config[f.key] !== '');
};

export const findInvalidStages = (pipeline = []) => {
  const available = new Set();
  const invalid = [];

  pipeline.forEach((stage) => {
    const io = stageIo(stage.type);
    if (!io) return;

    // A kind is also there when one of the stage's own input fields that accepts it is set (an uploaded dataset).
    const missing = io.requires.filter((r) => !available.has(r) && !suppliedByConfig(stage, r));
    if (missing.length) invalid.push({ stage, missing });

    io.produces.forEach((a) => available.add(a));
  });

  return invalid;
};

/**
 * Artifact-reference fields whose target stage or output no longer exists.
 * Returns [{ stage, fieldKey, fieldLabel, ref }]
 */
export const findBrokenArtifactRefs = (pipeline = []) => {
  const producedIds = new Set(
    getAvailableArtifacts(pipeline).map((a) => `${a.stageId}:${a.outputKey}`)
  );

  const broken = [];
  pipeline.forEach((stage) => {
    const def = STAGE_DEFINITIONS.find((d) => d.id === stage.type);
    if (!def) return;

    const allFields = [
      ...(def.fields || []),
      ...(def.advancedFields || []),
    ];

    allFields.forEach((f) => {
      if (f.type !== 'artifact') return;
      const ref = parseArtifact(stage.config?.[f.key]);
      if (!ref) return;
      if (!producedIds.has(`${ref.stageId}:${ref.outputKey}`)) {
        broken.push({
          stage,
          fieldKey: f.key,
          fieldLabel: f.label,
          ref,
        });
      }
    });
  });

  return broken;
};