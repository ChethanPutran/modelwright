// Calls of the Model Studio sub-screens (d21 "Model Studio"; contracts in backend/src/backend/api/schemas).
import { apiService } from '../../services/api.jsx';

const graph = (graphId) => `/model-graphs/${encodeURIComponent(graphId)}`;
const req = (path, options) => apiService.request(path, options);

// ---- existing endpoints -----------------------------------------------------------------------------------------
export const getComponents = () => req('/model-studio/components');
export const validatePackage = (pkg, { definition = null, target = null, dryRun = false } = {}) =>
  req('/model-studio/validate', { method: 'POST', data: { package: pkg, definition, target, dry_run: dryRun } });
export const generateCode = (pkg) => req('/model-studio/codegen', { method: 'POST', data: { package: pkg } });
export const getGraph = (graphId) => req(graph(graphId));
export const getRevisions = (graphId) => req(`${graph(graphId)}/revisions`);
export const getRevision = (graphId, revision) => req(`${graph(graphId)}/revisions/${encodeURIComponent(revision)}`);
export const saveGraph = (graphId, pkg) => req(graph(graphId), { method: 'PUT', data: { package: pkg } });
export const getDatasets = () => req('/datasets');
export const getStages = () => req('/pipelines/stages');

// ---- CodeView ---------------------------------------------------------------------------------------------------
export const syncCode = (data) => req('/model-studio/code-sync', { method: 'POST', data });

// ---- ComponentLibrary -------------------------------------------------------------------------------------------
const custom = (id) => `/model-studio/custom-components${id ? `/${encodeURIComponent(id)}` : ''}`;
export const listCustomComponents = () => req(custom());
export const createCustomComponent = (data) => req(custom(), { method: 'POST', data });
export const updateCustomComponent = (id, data) => req(custom(id), { method: 'PUT', data });
export const deleteCustomComponent = (id) => req(custom(id), { method: 'DELETE' });
export const testCustomComponent = (id, data = {}) => req(`${custom(id)}/test`, { method: 'POST', data });
export const registerCustomComponent = (id) => req(`${custom(id)}/register`, { method: 'POST' });

// ---- TensorInspector --------------------------------------------------------------------------------------------
export const listInspections = (graphId) => req(`${graph(graphId)}/inspections`);
export const startInspection = (graphId, data) => req(`${graph(graphId)}/inspections`, { method: 'POST', data });
export const getInspection = (graphId, id) => req(`${graph(graphId)}/inspections/${encodeURIComponent(id)}`);
export const getAttention = (graphId, id, params) =>
  req(`${graph(graphId)}/inspections/${encodeURIComponent(id)}/attention`, { params });

// ---- CoEditing --------------------------------------------------------------------------------------------------
// The live room's snapshot (the socket's first message; GET returns it too).
export const getLiveRoom = (graphId) => req(`${graph(graphId)}/live`);
export const listComments = (graphId, status = 'open') => req(`${graph(graphId)}/comments`, { params: { status } });
export const addComment = (graphId, data) => req(`${graph(graphId)}/comments`, { method: 'POST', data });
export const replyComment = (graphId, commentId, text) =>
  req(`${graph(graphId)}/comments/${encodeURIComponent(commentId)}/replies`, { method: 'POST', data: { text } });
// A graph thread and its replies are comments of the project's comment store: edit and delete use those routes.
export const editComment = (commentId, text) =>
  req(`/comments/${encodeURIComponent(commentId)}`, { method: 'PATCH', data: { text } });
export const deleteComment = (commentId) => req(`/comments/${encodeURIComponent(commentId)}`, { method: 'DELETE' });
export const resolveComment = (graphId, commentId, resolved) =>
  req(`${graph(graphId)}/comments/${encodeURIComponent(commentId)}`, { method: 'PATCH', data: { resolved } });

// ---- GraphDiff --------------------------------------------------------------------------------------------------
/** From `base` of this graph to `head`, a revision of `otherGraph` when one is given. */
export const getGraphDiff = (graphId, base, head, otherGraph = null) =>
  req(`${graph(graphId)}/diff`, { params: { base, head, ...(otherGraph ? { other_graph: otherGraph } : {}) } });
export const listGraphs = () => req('/model-graphs');
export const getGraphRuns = (graphId, revision = null) =>
  req(`${graph(graphId)}/runs`, { params: revision ? { revision } : {} });

// ---- Assistant --------------------------------------------------------------------------------------------------
const conv = (id) => `/assistant/conversations${id ? `/${encodeURIComponent(id)}` : ''}`;
export const startConversation = (context) => req(conv(), { method: 'POST', data: { context } });
export const getConversation = (id) => req(conv(id));
export const sendMessage = (id, data) => req(`${conv(id)}/messages`, { method: 'POST', data });
/** Send a message and stream the reply: onEvent('text' | 'tool' | 'message' | 'error', data); resolves with the stored
 *  reply message, rejects when the model failed (nothing is stored then). */
export const streamMessage = async (id, data, onEvent) => {
  let reply = null;
  let failure = null;
  await apiService.stream(`${conv(id)}/messages/stream`, data, (event, payload) => {
    if (event === 'message') reply = payload;
    else if (event === 'error') failure = payload;
    onEvent(event, payload);
  });
  if (failure) throw Object.assign(new Error(failure.detail), { detail: failure.detail, httpStatus: failure.status });
  if (!reply) throw new Error('The assistant stopped before answering');
  return reply;
};
export const patchProposal = (id, proposalId, data) =>
  req(`${conv(id)}/proposals/${encodeURIComponent(proposalId)}`, { method: 'PATCH', data });
