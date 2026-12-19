// Calls of the Training recipe screen (d21 "TrainingRecipe"). Planned endpoints answer with their contract example.
import { apiService } from '../../services/api';

const recipe = (id) => `/recipes/${encodeURIComponent(id)}`;

export const listRecipes = () => apiService.request('/recipes');
export const getRecipe = (id) => apiService.request(recipe(id));
/** Save a new revision: `{ settings }` from the form or `{ yaml }` from the YAML view, with the recipe's bindings. */
export const saveRecipe = (id, body) => apiService.request(recipe(id), { method: 'PUT', data: body });
/** Peak memory, time, cost and where it fits, for unsaved settings (null = the saved revision). */
export const estimateRecipe = (id, settings) => apiService.request(`${recipe(id)}/estimate`, { method: 'POST', data: { settings } });
export const runRecipe = (id, body) => apiService.request(`${recipe(id)}/run`, { method: 'POST', data: body });
export const getRecipeForm = (id) => apiService.request(`${recipe(id)}/form`);
/** The New Recipe dialog's fields. */
export const getRecipeCreateForm = () => apiService.request('/recipes/forms/create');
export const createRecipe = (body) => apiService.request('/recipes', { method: 'POST', data: body });
export const deleteRecipe = (id) => apiService.request(recipe(id), { method: 'DELETE' });
