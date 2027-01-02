import { apiService } from "../services/api.jsx";
import { offeredStages } from "./offeredStages.js";

/*
 * Stage definitions (names, form fields, options, defaults, produced
 * artifacts) come from the backend: GET /pipelines/stages.  The frontend only
 * keeps the mapping from a stage id to the API calls that start it and read
 * its status, for the stages that also run outside a pipeline.
 */

export const STAGE_TYPES = {
  DATA_COLLECTION: "data_collection",
  PREPROCESSING: "preprocessing",
  TOKENIZATION: "tokenization",
  FEATURIZE: "featurize",
  TRAINING: "training",
  FINETUNING: "finetuning",
  EVALUATION: "evaluation",
  OPTIMIZATION: "optimization",
  DEPLOYMENT: "deployment",
  BATCH_INFERENCE: "batch_inference",
  MODEL_GRAPH: "model_graph",
  DATA_PIPELINE: "data_pipeline",
  RELEASE: "release",
  WAIT_FOR_LABELS: "wait_for_labels",
};

const bind = (fn) => fn.bind(apiService);

const STAGE_API = {
  [STAGE_TYPES.DATA_COLLECTION]: {
    startApi: bind(apiService.createDataCollectionJob),
    statusApi: bind(apiService.getDataCollectionStatus),
  },
  [STAGE_TYPES.PREPROCESSING]: {
    startApi: bind(apiService.createPreprocessingJob),
    statusApi: bind(apiService.getPreprocessingStatus),
  },
  [STAGE_TYPES.TOKENIZATION]: {
    startApi: bind(apiService.createTokenizerJob),
    statusApi: bind(apiService.getTokenizerStatus),
  },
  // Runs only inside a pipeline (POST /pipelines/execute): there is no standalone start or status route.
  [STAGE_TYPES.FEATURIZE]: {},
  // Runs only inside a pipeline too: it builds a saved data pipeline into a dataset version.
  [STAGE_TYPES.DATA_PIPELINE]: {},
  // Registers the model of the step before it; runs only inside a pipeline.
  [STAGE_TYPES.RELEASE]: {},
  // Waits in a pipeline until people have labeled.
  [STAGE_TYPES.WAIT_FOR_LABELS]: {},
  [STAGE_TYPES.TRAINING]: {
    startApi: bind(apiService.createTrainingJob),
    statusApi: bind(apiService.getTrainingStatus),
  },
  [STAGE_TYPES.FINETUNING]: {
    startApi: bind(apiService.createFinetuningJob),
    statusApi: bind(apiService.getFinetuningStatus),
  },
  [STAGE_TYPES.EVALUATION]: {
    startApi: bind(apiService.createEvaluationJob),
    statusApi: bind(apiService.getEvaluationStatus),
  },
  [STAGE_TYPES.OPTIMIZATION]: {
    startApi: bind(apiService.createOptimizationJob),
    statusApi: bind(apiService.getOptimizationStatus),
  },
  [STAGE_TYPES.DEPLOYMENT]: {
    startApi: bind(apiService.createDeploymentJob),
    statusApi: bind(apiService.getDeploymentStatus),
  },
  [STAGE_TYPES.BATCH_INFERENCE]: {
    startApi: bind(apiService.createBatchInferenceJob),
    statusApi: bind(apiService.getBatchInferenceStatus),
  },
  [STAGE_TYPES.MODEL_GRAPH]: {
    startApi: bind(apiService.createModelGraphStepJob),
    statusApi: bind(apiService.getModelGraphStepStatus),
  },
};

/**
 * Filled in place by loadStageDefinitions() before the app renders, so every
 * module that imported it sees the backend's definitions.
 */
export const STAGE_DEFINITIONS = [];

/**
 * The builder's stage palette (GET /pipelines/stages `palette`): groups of rows, each naming a stage id, or a planned
 * stage (`stage: null`, with a note). Filled with STAGE_DEFINITIONS.
 */
export const STAGE_PALETTE = [];

/** The fields of a repeat's form (GET /pipelines/stages `repeat`). */
export const REPEAT_FIELDS = [];

/*
 * A catalog field may name an API path (`optionsUrl`) that lists its options,
 * with `optionsValue` / `optionsLabel` naming the item keys. It becomes the
 * `fetch_endpoint` that StageConfig already knows how to load.
 */
const withOptionsUrl = (field) => {
  if (!field.optionsUrl) return field;
  const valueKey = field.optionsValue || "value";
  const labelKey = field.optionsLabel || "label";
  return {
    ...field,
    fetch_endpoint: async () => {
      const data = await apiService.request(field.optionsUrl);
      const items = Array.isArray(data) ? data : [];
      const options = items.map((item) => ({
        value: item[valueKey],
        label: item[labelKey] ?? String(item[valueKey]),
      }));
      // A field that may stay empty (`allowEmpty`) lists "None" first.
      return field.allowEmpty ? [{ value: "", label: field.emptyLabel || "None" }, ...options] : options;
    },
  };
};

let loading = null;

export function loadStageDefinitions({ force = false } = {}) {
  if (loading && !force) return loading;
  loading = apiService
    .getStageCatalog()
    .then((data) => {
      const stages = Array.isArray(data?.stages) ? data.stages : [];
      if (!stages.length) throw new Error("The backend returned no pipeline stages");
      const defs = offeredStages(stages, STAGE_API).map((s) => ({
        ...s,
        fields: (s.fields || []).map(withOptionsUrl),
        advancedFields: (s.advancedFields || []).map(withOptionsUrl),
      }));
      STAGE_DEFINITIONS.splice(0, STAGE_DEFINITIONS.length, ...defs);
      STAGE_PALETTE.splice(0, STAGE_PALETTE.length, ...(Array.isArray(data?.palette) ? data.palette : []));
      REPEAT_FIELDS.splice(0, REPEAT_FIELDS.length, ...(Array.isArray(data?.repeat) ? data.repeat : []));
      return STAGE_DEFINITIONS;
    })
    .catch((err) => {
      loading = null; // allow a retry
      throw err;
    });
  return loading;
}

export const getStageDefinition = (type) =>
  STAGE_DEFINITIONS.find((d) => d.id === type);

/** The backend's default for one field of a stage, or `fallback`. */
export function stageFieldDefault(type, key, fallback = undefined) {
  const def = getStageDefinition(type);
  const field = [...(def?.fields || []), ...(def?.advancedFields || [])]
    .find((f) => f.key === key);
  return field?.default ?? fallback;
}
