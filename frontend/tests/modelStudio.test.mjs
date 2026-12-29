// Unit tests for Model Studio's pure modules (run with `npm test`; node:test, no browser).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { instancePreview, moveNode, removeElements, setDefinitionParams, setParam } from '../src/pages/ModelStudio/mgirOps.js';
import { createStudioStore, record } from '../src/pages/ModelStudio/store.js';

const canon = (v) =>
  JSON.stringify(v, (k, x) => (x && typeof x === 'object' && !Array.isArray(x) ? Object.fromEntries(Object.entries(x).sort()) : x));

const basePackage = () => ({
  name: 'm',
  submodels: { model: { definition: 'Model' } },
  definitions: {
    Model: {
      inputs: [{ name: 'x' }],
      outputs: [{ name: 'y' }],
      nodes: [
        { id: 'a', uid: 'a', op: 'core.nn.Linear@1', params: { out_features: 4 } },
        { id: 'b', uid: 'b', op: 'core.nn.ReLU@1', params: {} },
      ],
      edges: [
        { src: '$in:x', dst: 'a:x' },
        { src: 'a:out', dst: 'b:x' },
      ],
    },
    Other: { inputs: [], outputs: [], nodes: [], edges: [] },
  },
  layout: { Model: { a: [0, 0], b: [0, 100] } },
});

test('an edit is stored as the patches of the paths that changed', () => {
  const store = createStudioStore({ graphId: null, pkg: basePackage(), dirty: false });
  const before = store.getState().doc.pkg;
  store.getState().commit((p) => setParam(p, 'a', 'out_features', 8));
  const { past, doc } = store.getState();
  assert.equal(past.length, 1);
  assert.deepEqual(past[0].redo.map((p) => p.path), [['definitions', 'Model', 'nodes', 0, 'params', 'out_features']]);
  assert.equal(doc.pkg.definitions.Other, before.definitions.Other, 'unchanged subtrees are shared');
  assert.equal(doc.dirty, true);
});

test('undo and redo walk the whole history; a drag is one entry; no-ops are not recorded', () => {
  const original = basePackage();
  const store = createStudioStore({ graphId: null, pkg: basePackage(), dirty: false });
  const s = () => store.getState();
  s().commit((p) => setParam(p, 'a', 'out_features', 8));
  s().beginGesture();
  s().replace((p) => moveNode(p, 'a', { x: 5, y: 5 }));
  s().replace((p) => moveNode(p, 'a', { x: 50, y: 60 }));
  s().endGesture();
  s().commit((p) => removeElements(p, ['a'], []));
  s().commit((p) => p);
  assert.equal(s().past.length, 3);

  s().undo();
  assert.deepEqual(s().doc.pkg.layout.Model.a, [50, 60]);
  s().undo();
  s().undo();
  assert.equal(canon(s().doc.pkg), canon(original));
  s().undo(); // nothing left: no change
  assert.equal(canon(s().doc.pkg), canon(original));

  s().redo();
  s().redo();
  assert.deepEqual(s().doc.pkg.layout.Model.a, [50, 60]);
  s().undo();
  s().commit((p) => setParam(p, 'b', 'inplace', true));
  assert.equal(s().future.length, 0, 'a new edit clears redo');
});

test('view changes and metadata do not enter the history', () => {
  const store = createStudioStore({ graphId: null, pkg: basePackage(), dirty: false });
  store.getState().view((p) => ({ ...p, layout: { ...p.layout, $editing: 'Other' } }));
  store.getState().setMeta({ graphId: 'mg_1', dirty: false });
  assert.equal(store.getState().past.length, 0);
  assert.equal(store.getState().doc.graphId, 'mg_1');
});

test('record reconciles arrays and keys', () => {
  const { pkg, entry } = record({ k: [1, 2, 3], o: { z: 1 } }, { k: [1, 3], o: { z: 1 }, n: null });
  assert.deepEqual(pkg, { k: [1, 3], o: { z: 1 }, n: null });
  assert.ok(entry.undo.length > 0);
  assert.equal(record(pkg, pkg).entry, null);
});

test('renaming a definition parameter follows into expressions, dims and instances', () => {
  const pkg = basePackage();
  pkg.definitions.Block = {
    params: [{ name: 'width', type: 'int', default: 4 }],
    inputs: [{ name: 'x', type: { dtype: 'float32', shape: ['B', 'width'] } }],
    outputs: [{ name: 'y' }],
    nodes: [{ id: 'fc', op: 'core.nn.Linear@1', params: { in_features: '=width', out_features: '=2*width_max+width' } }],
    edges: [],
  };
  pkg.definitions.Model.nodes.push({ id: 'blk', op: 'Block', params: { width: 8, gone: 1 } });
  const next = setDefinitionParams(pkg, 'Block', [{ name: 'hidden', type: 'int', default: 4 }], { from: 'width', to: 'hidden' });
  assert.deepEqual(next.definitions.Block.nodes[0].params, { in_features: '=hidden', out_features: '=2*width_max+hidden' });
  assert.deepEqual(next.definitions.Block.inputs[0].type.shape, ['B', 'hidden']);
  assert.deepEqual(next.definitions.Model.nodes.at(-1).params, { hidden: 8 });
  assert.equal(pkg.definitions.Block.nodes[0].params.in_features, '=width', 'the input package is not changed');
});

test('an instance preview lays out the definition inside a frame', () => {
  const pkg = basePackage();
  pkg.definitions.Block = {
    params: [],
    inputs: [{ name: 'x' }],
    outputs: [{ name: 'y' }],
    nodes: [{ id: 'fc', op: 'core.nn.Linear@1', params: {} }],
    edges: [
      { src: '$in:x', dst: 'fc:x' },
      { src: 'fc:out', dst: '$out:y' },
    ],
  };
  pkg.layout.Block = { '$in:x': [100, 0], fc: [100, 120], '$out:y': [100, 240] };
  const preview = instancePreview(pkg, { id: 'blk', op: 'Block', params: {} });
  assert.deepEqual(preview.children.map((c) => c.id), ['blk/$in:x', 'blk/fc', 'blk/$out:y']);
  assert.deepEqual(preview.children[0].position, { x: 24, y: 44 });
  assert.deepEqual(preview.edges.map((e) => [e.source.node, e.target.node]), [['blk/$in:x', 'blk/fc'], ['blk/fc', 'blk/$out:y']]);
  assert.equal(instancePreview(pkg, { id: 'n', op: 'Missing' }), null);
});

test('a discriminator is typed from the generator output and flattens images', async () => {
  const { addDiscriminator, editingName } = await import('../src/pages/ModelStudio/mgirOps.js');
  const table = addDiscriminator(basePackage(), { dtype: 'float32', shape: ['B', '5'] });
  const d = table.definitions[table.submodels.discriminator.definition];
  assert.equal(editingName(table), 'Discriminator');
  assert.deepEqual(d.inputs[0].type.shape, ['B', 5]);
  assert.deepEqual(d.nodes.map((n) => n.op), ['core.nn.Linear@1', 'core.act.LeakyReLU@1', 'core.nn.Linear@1']);
  assert.equal(d.nodes[0].params.in_features, 5);
  const image = addDiscriminator(basePackage(), { dtype: 'float32', shape: ['B', '1', '8', '8'] });
  const di = image.definitions.Discriminator;
  assert.equal(di.nodes[0].op, 'core.tensor.Flatten@1');
  assert.equal(di.nodes[1].params.in_features, 64);
  assert.equal(editingName(addDiscriminator(table, null)), 'Discriminator', 'reopens the existing discriminator');
});

test('a node says which page of the paper it comes from', async () => {
  const { sourceText } = await import('../src/pages/ModelStudio/mgirOps.js');
  assert.equal(sourceText({ 'x-source': { page: 4, quote: 'h = 8', stated: true } }), 'From the paper, page 4');
  assert.equal(sourceText({ 'x-source': { page: 4, stated: false } }), 'Not stated in the paper, page 4');
  assert.equal(sourceText({ 'x-source': { stated: false } }), 'Not stated in the paper');
  assert.equal(sourceText({ id: 'fc' }), null);
  assert.equal(sourceText({ 'x-source': 'page 4' }), null);
});

test('editing a node keeps its source annotation', () => {
  const pkg = basePackage();
  pkg['x-paper'] = { source: 'doc-explainer', role: 'baseline' };
  pkg.definitions.Model.nodes[0]['x-source'] = { page: 4, stated: true };
  const next = setParam(pkg, 'a', 'out_features', 8);
  assert.deepEqual(next['x-paper'], { source: 'doc-explainer', role: 'baseline' });
  assert.deepEqual(next.definitions.Model.nodes[0]['x-source'], { page: 4, stated: true });
});
