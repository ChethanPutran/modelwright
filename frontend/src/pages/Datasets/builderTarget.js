// Where a dataset goes in the pipeline builder: text goes through preprocessing first; tables and image folders train
// a Model Studio graph; episodes go to the first step that reads them (from a plugin; null when none is on). Shared by the Datasets list and the dataset explorer.
import { EPISODE_KINDS } from '../../utils/episodes.js';

const readerOf = (dataset, stages) => {
  for (const stage of stages) {
    const field = (stage.fields || []).find((f) => f.type === 'artifact' && (f.accept || []).includes(dataset.kind));
    if (field) return { stage: stage.id, config: { [field.key]: dataset.path }, label: stage.name };
  }
  return null;
};

export const builderTarget = (dataset, stages = []) => (EPISODE_KINDS.includes(dataset.kind) ? readerOf(dataset, stages) : dataset.kind === 'text'
  ? { stage: 'preprocessing', config: { input_path: dataset.path }, label: 'Preprocess' }
  : { stage: 'training', config: { model_type: 'graph', dataset_path: dataset.path }, label: 'Train a graph' });
