import assert from 'node:assert/strict';
import { test } from 'node:test';
import { bodyPlaceholder, buildTryBody, needsImage } from '../src/pages/Deployments/tryBody.js';

test('graph image models send the picture in images', () => {
  assert.deepEqual(buildTryBody({ inputKind: 'image_folder', route: '/predict', image: 'AAA' }), { images: ['AAA'] });
});

test('captioning models send image and prompt to /caption, leaving an empty prompt out', () => {
  assert.deepEqual(buildTryBody({ inputKind: 'image_text', route: '/caption', image: 'AAA', prompt: ' What is it? ' }),
    { image: 'AAA', prompt: 'What is it?' });
  assert.deepEqual(buildTryBody({ inputKind: 'image_text', route: '/caption', image: 'AAA', prompt: '   ' }), { image: 'AAA' });
});

test('captioning models on the shared /predict route use inputs and parameters', () => {
  assert.deepEqual(buildTryBody({ inputKind: 'image_text', route: '/predict', image: 'AAA', prompt: 'Describe' }),
    { inputs: ['AAA'], parameters: { prompt: 'Describe' } });
  assert.deepEqual(buildTryBody({ inputKind: 'image_text', route: '/predict', image: 'AAA' }), { inputs: ['AAA'], parameters: {} });
});

test('tables and text send the typed JSON, and bad JSON is an error the screen can show', () => {
  assert.deepEqual(buildTryBody({ inputKind: 'tabular', route: '/predict', json: '{"inputs": [[1, 2]]}' }), { inputs: [[1, 2]] });
  assert.deepEqual(buildTryBody({ inputKind: 'text', route: '/generate', json: '' }), {});
  assert.throws(() => buildTryBody({ inputKind: 'text', route: '/generate', json: '{oops' }), SyntaxError);
});

test('only picture inputs ask for a file', () => {
  assert.equal(needsImage('image_folder'), true);
  assert.equal(needsImage('image_text'), true);
  assert.equal(needsImage('tabular'), false);
  assert.equal(needsImage('text'), false);
});

test('the suggested body for a table is one the server takes', () => {
  assert.match(bodyPlaceholder('tabular'), /^\{"inputs": /);
  assert.match(bodyPlaceholder('text'), /^\{"prompt": /);
});
