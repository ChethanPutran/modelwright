import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dataPipelineIdOf } from '../src/utils/dataInput.js';

const stages = [
  { id: 'dp-1', type: 'data_pipeline', config: { pipeline_id: 'dpl_1' } },
  { id: 'feat-1', type: 'featurize', config: { dataset_path: '@stage:dp-1:clean_data' } },
  { id: 'col-1', type: 'data_collection', config: {} },
  { id: 'loop-1', type: 'featurize', config: { dataset_path: '@stage:loop-1:clean_data' } },
];

test('the data pipeline behind a stage is found through the steps that pass data on', () => {
  assert.equal(dataPipelineIdOf(stages, { dataset_path: '@stage:dp-1:clean_data' }), 'dpl_1');
  assert.equal(dataPipelineIdOf(stages, { dataset_path: '@stage:feat-1:clean_data' }), 'dpl_1');
  assert.equal(dataPipelineIdOf(stages, { dataset: '@stage:feat-1:clean_data' }), 'dpl_1');
});

test('there is none for a literal path, other sources, a missing step or a loop', () => {
  assert.equal(dataPipelineIdOf(stages, { dataset_path: '/data/x.csv' }), null);
  assert.equal(dataPipelineIdOf(stages, { dataset_path: '@stage:col-1:raw_data' }), null);
  assert.equal(dataPipelineIdOf(stages, { dataset_path: '@stage:gone:clean_data' }), null);
  assert.equal(dataPipelineIdOf(stages, { dataset_path: '@stage:loop-1:clean_data' }), null);
  assert.equal(dataPipelineIdOf(stages, {}), null);
});

test('an uploaded dataset is found by the path in the data input', async () => {
  const { uploadedDatasetOf } = await import('../src/utils/dataInput.js');
  const datasets = [{ id: 'ds_1', path: '/var/data/ds_1/churn' }, { id: 'ds_2', path: '/var/data/ds_2/notes' }];
  assert.equal(uploadedDatasetOf(datasets, { dataset_path: '/var/data/ds_2/notes' }).id, 'ds_2');
  assert.equal(uploadedDatasetOf(datasets, { dataset_path: '@stage:dp-1:clean_data' }), null);
  assert.equal(uploadedDatasetOf(datasets, { dataset_path: '/elsewhere' }), null);
  assert.equal(uploadedDatasetOf(datasets, {}), null);
});

test('a step fed by an arrow gets its data source through the wiring, across steps that pass data on', async () => {
  const { dataSourceOf } = await import('../src/utils/dataInput.js');
  const chain = [
    { id: 'dp-1', type: 'data_pipeline', config: { pipeline_id: 'dpl_1' } },
    { id: 'pre-1', type: 'preprocessing', config: {} },
    { id: 'feat-1', type: 'featurize', config: {} },
    { id: 'col-1', type: 'data_collection', config: {} },
  ];
  const arrows = { 'feat-1': 'pre-1', 'pre-1': 'dp-1', 'feat-2': 'col-1' };
  const sourceOf = (id) => arrows[id] || null;

  assert.deepEqual(dataSourceOf(chain, {}, { sourceOf, stepId: 'feat-1' }), { pipelineId: 'dpl_1' });
  assert.deepEqual(dataSourceOf(chain, { dataset_path: '/var/data/x.csv' }, { sourceOf, stepId: 'feat-1' }), { path: '/var/data/x.csv' });
  assert.equal(dataSourceOf(chain, {}, { sourceOf, stepId: 'feat-2' }), null);
  assert.equal(dataSourceOf(chain, {}, { stepId: 'feat-1' }), null);
  const fromUpload = [{ id: 'pre-2', type: 'preprocessing', config: { dataset_path: '/var/data/up.csv' } }];
  assert.deepEqual(dataSourceOf(fromUpload, { dataset_path: '@stage:pre-2:clean_data' }), { path: '/var/data/up.csv' });
});
