// The pipeline canvas model: placement, edge sides and the status texts of the Workspace design.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const m = await import('../src/pages/Dashboard/components/builder/canvasModel.js');

test('nodes without a position are placed by level; saved positions are kept', () => {
  const placed = m.placeNodes(
    [{ id: 'a' }, { id: 'b' }, { id: 'c', position: { x: 5, y: 6 } }],
    [{ source: 'a', target: 'b' }],
  );
  assert.deepEqual(placed.map((n) => n.position), [{ x: 16, y: 40 }, { x: 186, y: 40 }, { x: 5, y: 6 }]);
});

test('edges run across a row, down a column, or down then across', () => {
  assert.deepEqual(m.edgeSides({ x: 16, y: 40 }, { x: 186, y: 40 }), { from: 'right', to: 'left' });
  assert.deepEqual(m.edgeSides({ x: 186, y: 40 }, { x: 186, y: 190 }), { from: 'right', to: 'left' });
  assert.deepEqual(m.edgeSides({ x: 186, y: 190 }, { x: 356, y: 340 }), { from: 'right', to: 'left' });
});

// Every line starts at the source's output dot (right edge, 33 px down) and ends at the target's input dot (left edge).
const ends = (d) => {
  const points = d.split(/[ML]/).filter(Boolean).map((p) => p.trim().split(' ').map(Number));
  return { first: points[0], last: points[points.length - 1], points };
};

test('lines run from the output dot to the input dot, whatever the layout', () => {
  const layouts = [
    [{ x: 16, y: 40 }, { x: 186, y: 40 }], // same row, forward
    [{ x: 16, y: 40 }, { x: 170, y: 40 }], // same row, cards close together
    [{ x: 16, y: 40 }, { x: 170, y: 120 }], // close together, next row
    [{ x: 16, y: 40 }, { x: 186, y: 190 }], // next row, forward
    [{ x: 186, y: 40 }, { x: 186, y: 190 }], // straight below
    [{ x: 356, y: 40 }, { x: 16, y: 40 }], // same row, backwards
    [{ x: 356, y: 190 }, { x: 16, y: 40 }], // up and backwards
  ];
  for (const [a, b] of layouts) {
    for (const path of [m.edgePath(a, b), m.impliedPath(a, b)]) {
      const { first, last, points } = ends(path);
      assert.deepEqual(first, [a.x + m.NODE_W, a.y + 33], path);
      assert.deepEqual(last, [b.x, b.y + 33], path);
      for (let i = 1; i < points.length; i += 1) {  // only right angles
        assert.ok(points[i][0] === points[i - 1][0] || points[i][1] === points[i - 1][1], path);
      }
      assert.ok(points[1][0] > first[0], `leaves the dot to the right: ${path}`);
      assert.ok(points[points.length - 2][0] < last[0] || points.length === 2, `enters the dot from the left: ${path}`);
    }
  }
});

test('status texts follow the design', () => {
  assert.equal(m.runningDetail({ status: 'running', progress: 0.64, epoch: 19, epochs: 30 }), 'Epoch 19 / 30 · 64%');
  assert.deepEqual(m.statusLine({ status: 'completed', label: 'Pinned' }), { mark: '●', text: 'Pinned', tone: 'success' });
  assert.deepEqual(m.statusLine({ status: 'queued' }), { mark: '○', text: 'Waiting', tone: 'secondary' });
  assert.equal(m.inspectorStatus({ status: 'running', epoch: 19, epochs: 30 }).text, 'Running · epoch 19 of 30');
  assert.equal(m.elapsed('2026-12-18T06:05:48Z', Date.parse('2026-12-18T06:12:00Z')), '06:12');
  assert.equal(m.resourcesText({ cpus: 8, ram_gb: 12, gpus: 0 }), 'CPU 8 · RAM 12 GB · GPU none');
  assert.equal(m.settingText(0.0003), '3e-4');
  assert.equal(m.settingText(30), '30');
});

test('an edge is active from the running step to the next one', () => {
  assert.equal(m.edgeActive({ status: 'running' }, { status: 'queued' }), true);
  assert.equal(m.edgeActive({ status: 'running' }, { status: 'waiting' }), false);
});

test('draft steps snake four to a row and show their problems', () => {
  const steps = Array.from({ length: 8 }, (_, i) => ({ id: `s${i}`, name: `S${i}` }));
  const { nodes, edges } = m.draftCanvas({ status: 'pending', steps, problems: [{ step_id: 's4' }] });
  assert.deepEqual(nodes.map((n) => [n.position.x, n.position.y]),
    [[20, 60], [215, 60], [410, 60], [605, 60], [605, 230], [410, 230], [215, 230], [20, 230]]);
  assert.equal(nodes[4].tag, 'Draft · 1 problem');
  assert.equal(nodes[0].tag, 'Draft · not applied');
  assert.equal(edges.length, 7);
  assert.equal(m.draftCanvas({ status: 'applied', steps }).nodes.length, 0);
});

test('a builder pipeline is saved as a document with placed nodes and its input edges', () => {
  const doc = m.documentFromStages(
    [{ id: 'prep', type: 'preprocessing', name: 'Prep', config: { a: 1 } }, { id: 'train', type: 'training', name: 'Train', config: {} }],
    [{ source: 'prep', target: 'train', data: { fields: [{ fieldKey: 'dataset_path' }] } }],
  );
  assert.deepEqual(doc.edges, [{ source: 'prep', target: 'train', input: 'dataset_path' }]);
  assert.deepEqual(doc.nodes.map((n) => [n.id, n.settings, n.position]), [
    ['prep', { a: 1 }, { x: 16, y: 40 }],
    ['train', {}, { x: 186, y: 40 }],
  ]);
});

test('a Training step shows its data, model and recipe, not the recipe\'s hyperparameters', async () => {
  const { stepOnly } = await import('../src/utils/stageConfig.js');
  const def = {
    id: 'training',
    stepFields: ['model_name', 'dataset_path', 'recipe'],
    fields: [{ key: 'model_name' }, { key: 'dataset_path', type: 'artifact' }, { key: 'recipe' }],
    advancedFields: [{ key: 'num_epochs' }, { key: 'learning_rate' }],
  };
  const shown = m.inspectorFields(def, {});
  assert.deepEqual(shown.controls.map((f) => f.key), ['model_name', 'recipe']);
  assert.deepEqual(stepOnly(def).advancedFields, []);
  const other = { id: 'evaluation', fields: [{ key: 'a' }], advancedFields: [{ key: 'b' }] };
  assert.equal(stepOnly(other), other);
});
