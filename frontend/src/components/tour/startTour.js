// Start the product tour on request (Help menu, "New here?" card), whether or not it was completed before.
import { apiService } from '../../services/api.jsx';
import { isProjectChosen } from '../../services/project.js';
import { useTourStore } from './tourStore.js';

export const getTour = () => apiService.request('/onboarding/tour');
export const completeTour = () => apiService.request('/onboarding/tour/complete', { method: 'POST' });

export async function startTour() {
  useTourStore.getState().open(await getTour(), isProjectChosen());
}
