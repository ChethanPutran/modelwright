// Calls of the Training recipe screen (d21 "TrainingRecipe"). Planned endpoints answer with their contract example.
import { apiService } from '../../services/api';

const recipe = (id) => `/recipes/${encodeURIComponent(id)}`;

export const listRecipes = () => apiService.request('/recipes');
/** The recipe, or with `revision` the recipe as it was at that revision (read only in the editor). */
export const getRecipe = (id, revision) => apiService.request(recipe(id), { params: revision ? { revision } : undefined });
/** Save a new revision: `{ settings }` from the form or `{ yaml }` from the YAML view, with the recipe's bindings. */
export const saveRecipe = (id, body) => apiService.request(recipe(id), { method: 'PUT', data: body });
/** Peak memory, time, cost and where it fits, for unsaved settings (null = the saved revision). */
export const estimateRecipe = (id, settings) => apiService.request(`${recipe(id)}/estimate`, { method: 'POST', data: { settings } });
export const runRecipe = (id, body) => apiService.request(`${recipe(id)}/run`, { method: 'POST', data: body });
export const getRecipeForm = (id, revision) => apiService.request(`${recipe(id)}/form`, { params: revision ? { revision } : undefined });
/** The New Recipe dialog's fields. */
export const getRecipeCreateForm = () => apiService.request('/recipes/forms/create');
export const createRecipe = (body) => apiService.request('/recipes', { method: 'POST', data: body });
export const deleteRecipe = (id, force = false) => apiService.request(recipe(id), { method: 'DELETE', params: force ? { force: true } : undefined });
/** The recipe checked against a saved pipeline (D22 §4.4): { ok, steps_using_recipe, problems, orphaned_settings, invalid_settings }. */
export const checkRecipe = (id, pipelineId) => apiService.request(`${recipe(id)}/check`, { params: { pipeline_id: pipelineId } });
/** A new revision without the settings the training stage no longer accepts. */
export const tidyRecipe = (id) => apiService.request(`${recipe(id)}/tidy`, { method: 'POST' });
export const listSavedPipelines = () => apiService.request('/pipelines/definitions');
/** The saved pipelines with a step that names the recipe: [{ id, name, revision }]. */
export const listRecipePipelines = (id) => apiService.request(`${recipe(id)}/pipelines`);
/** One stage's settings as editor sections (GET /recipes/stage-forms/{stage}), for the stages a recipe holds besides training. */
export const getStageForm = (stage, settings) =>
  apiService.request(`/recipes/stage-forms/${encodeURIComponent(stage)}`, { params: { settings: JSON.stringify(settings || {}) } });
/** The stage catalog: { stages: [{ id, name, ... }] }. */
export const getStages = () => apiService.getStageCatalog();
/** Columns of the dataset a recipe is bound to (name, type, missing, common values), for settings that name a column. */
export const getDatasetColumns = (id, version) =>
  apiService.request(`/datasets/${encodeURIComponent(id)}/columns`, { params: version ? { version } : undefined });
/** A recipe seeded from a saved pipeline: its Training step, graph, dataset and the settings of its other stages. */
export const createRecipeFromPipeline = (name, pipelineId) =>
  apiService.request('/recipes/from-pipeline', { method: 'POST', data: { name, pipeline_id: pipelineId } });
