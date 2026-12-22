// The run request of the Builder's pipeline and the server's validation of it (POST /pipelines/validate, ISS-0538).
// Validate and Run send the same document the run would send, so the server checks exactly what it would run.

/** The pipeline_json that POST /pipelines/execute (and /pipelines/validate) takes for the Builder's stages. */
export const pipelineJsonOf = (pipeline) => ({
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
});

/**
 * The body of POST /pipelines/validate: a saved pipeline's document as it is on the canvas (with edits not saved yet),
 * else the Builder's stages.
 */
export const validationBody = ({ definition = null, pipeline = [] }) => (definition
  ? { name: definition.name, document: definition.document }
  : pipelineJsonOf(pipeline));

const problemMessage = (p) => {
  const where = p.step ? `${p.step}: ` : '';
  const field = p.field ? `${p.field}: ` : '';
  return `${where}${field}${p.message}`;
};

/**
 * The Problems-tab entries of a validation response: one error per problem the server found, with the step it is
 * about (stepId, null for the whole pipeline). An older server that sends only `errors` still shows them.
 */
export const validationProblems = (response) => {
  if (!response || response.valid) return [];
  const structured = Array.isArray(response.problems) ? response.problems : [];
  if (structured.length) {
    return structured.map((p) => ({ severity: 'error', message: problemMessage(p), stepId: p.step_id ?? null, source: 'server' }));
  }
  const errors = Array.isArray(response.errors) && response.errors.length ? response.errors : [response.message || 'The pipeline is invalid'];
  return errors.map((message) => ({ severity: 'error', message: String(message), stepId: null, source: 'server' }));
};
