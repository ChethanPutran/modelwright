import test from 'node:test';
import assert from 'node:assert/strict';
import { chosenPicture, pictureOptions } from '../src/pages/Runs/RunsView/runPictures.js';

const picture = (node_id, step) => ({ node_id, step_name: node_id, step, content_url: `/${node_id}/${step}` });

test('the newest picture shows until another is chosen, also when a newer one arrives', () => {
  const two = [picture('train', 200), picture('train', 400)];
  assert.equal(chosenPicture(two, null).step, 400);
  assert.equal(chosenPicture([...two, picture('train', 600)], null).step, 600);
  assert.equal(chosenPicture([...two, picture('train', 600)], '/train/200').step, 200);
  assert.equal(chosenPicture([], null), null);
  assert.equal(chosenPicture(undefined, null), null);
});

test('pictures are named by step, and by the step that made them when several did', () => {
  assert.deepEqual(pictureOptions([picture('train', 200)]), [{ id: '/train/200', label: 'Step 200' }]);
  assert.deepEqual(pictureOptions([picture('gan', 5), picture('dit', 5)]).map((o) => o.label), ['gan · 5', 'dit · 5']);
});
