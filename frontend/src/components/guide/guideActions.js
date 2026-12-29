// What the buttons on a guided step's card do.
import { getStageDefinition } from '../../constants/pipelineStages.js';
import { apiService } from '../../services/api.jsx';
import { setBuilderPrefill } from '../../utils/builderPrefill.js';
import { saveBlob } from '../../utils/download.js';
import { fillIn, stageSettings } from './guideSteps.js';
import { pipelineStages } from './guideFacts.js';

const enc = encodeURIComponent;

/** Open the form of the step's stage on the canvas, filled in. */
export async function openStageForm(step, { progress, navigate, href, onPage }) {
  if (!getStageDefinition(step.stage)) throw new Error('The builder does not have this stage. Refresh the page; if it stays away, enable its plugin on the Plugins page.');
  const { stages, objects } = progress;
  setBuilderPrefill(step.stage, stageSettings(stages[step.stage], await pipelineStages(objects), objects));
  if (!onPage) navigate(href);
}

const ACTIONS = {
  download_data: async (step, { guide }) => {
    const blob = await apiService.request(`/sample-projects/guided/${enc(guide.id)}/data`, { responseType: 'blob' });
    saveBlob(blob, step.action_label.split(' ').pop());
  },
  // Replaces the steps in the user's data pipeline with the finished ones. The editor loads a pipeline once, so the page
  // is loaded again; the guide continues by itself.
  fill_data_pipeline: async (step, { progress, href }) => {
    const { materials, objects } = progress;
    const path = `/data-pipelines/${enc(objects.data_pipeline)}`;
    const { name, revision } = await apiService.request(path);
    await apiService.request(path, { method: 'PUT', data: { name, document: fillIn(materials.data_pipeline, objects), base_revision: revision } });
    window.location.assign(href);
  },
  open_sweep_form: async (step, { progress, navigate, href }) => {
    navigate(href, { state: { create: fillIn(progress.materials.sweep, progress.objects) } });
  },
  send_request: async (step, { progress }) => {
    const { materials, objects } = progress;
    if (!objects?.deployment) throw new Error('There is no deployment to send to yet.');
    const reply = await apiService.request(`/deployment/deployments/${enc(objects.deployment)}/predict`, {
      method: 'POST', data: { route: '/predict', body: materials.request },
    });
    if (reply.status_code >= 400) throw new Error(`The model did not accept the request (${reply.status_code}).`);
    return 'Sent. Monitoring measures the drift within a minute.';
  },
};

/** Do the step's action; resolves to a text to show, if any. */
export const runAction = (step, context) => ACTIONS[step.action](step, context);
