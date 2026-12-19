// Live co-editing operations (ISS-0121): local edits become GraphOps, others' batches apply to the canvas's package.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { applyOps, diffOps, mergeComment } from '../src/pages/ModelStudio/liveOps.js';
import { connect, moveNode, removeElements, renameNode, setParam } from '../src/pages/ModelStudio/mgirOps.js';

const basePackage = () => ({
  name: 'm',
  submodels: { model: { definition: 'Model' } },
  definitions: {
    Model: {
      inputs: [{ name: 'x' }],
      outputs: [{ name: 'y' }],
      nodes: [
        { id: 'a', uid: 'a', op: 'core.nn.Linear@1', params: { out_features: 4 } },
        { id: 'b', uid: 'b', op: 'core.act.ReLU@1', params: {} },
      ],
      edges: [
        { src: '$in:x', dst: 'a:x' },
        { src: 'a:out', dst: 'b:x' },
        { src: 'b:out', dst: '$out:y' },
      ],
    },
  },
  layout: { Model: { a: [0, 0], b: [0, 100] } },
});

test('a remote batch applies to the package the canvas draws', () => {
  const pkg = basePackage();
  const next = applyOps(pkg, [
    { op: 'set_param', node: 'a', param: 'out_features', value: 12 },
    { op: 'set_node', node: 'c', value: { id: 'c', uid: 'c', op: 'core.nn.Dropout@1', params: { p: 0.1 } } },
    { op: 'remove_edge', src: 'b:out', dst: '$out:y' },
    { op: 'add_edge', src: 'b:out', dst: 'c:x' },
    { op: 'set_layout', node: 'c', value: [0, 200] },
  ]);
  const def = next.definitions.Model;
  assert.equal(def.nodes[0].params.out_features, 12);
  assert.deepEqual(def.nodes.map((n) => n.id), ['a', 'b', 'c']);
  assert.ok(def.edges.some((e) => e.src === 'b:out' && e.dst === 'c:x'));
  assert.ok(!def.edges.some((e) => e.dst === '$out:y'));
  assert.deepEqual(next.layout.Model.c, [0, 200]);
  assert.equal(pkg.definitions.Model.nodes[0].params.out_features, 4, 'the input package is not changed');

  const removed = applyOps(next, [{ op: 'remove_node', node: 'b' }]);
  assert.ok(!removed.definitions.Model.nodes.some((n) => n.id === 'b'));
  assert.ok(!removed.definitions.Model.edges.some((e) => e.src.startsWith('b:') || e.dst.startsWith('b:')));
  assert.equal(removed.layout.Model.b, undefined);
  // An edit of a node someone removed meanwhile is skipped, as on the server.
  assert.deepEqual(applyOps(removed, [{ op: 'set_param', node: 'b', param: 'x', value: 1 }]), removed);
});

test('a remote whole package keeps the definition this person is looking at', () => {
  const pkg = basePackage();
  pkg.definitions.Sub = { inputs: [], outputs: [], nodes: [], edges: [] };
  pkg.layout.$editing = 'Sub';
  const incoming = { ...basePackage(), name: 'renamed' };
  incoming.definitions.Sub = { inputs: [], outputs: [], nodes: [], edges: [] };
  const next = applyOps(pkg, [{ op: 'replace_package', value: incoming }]);
  assert.equal(next.name, 'renamed');
  assert.equal(next.layout.$editing, 'Sub');
});

test('local edits become the smallest operations, and replay to the same package', () => {
  const pkg = basePackage();
  const edits = [
    (p) => setParam(p, 'a', 'out_features', 8),
    (p) => moveNode(p, 'b', { x: 40, y: 120 }),
    (p) => removeElements(p, [], ['a:out->b:x']),
    (p) => connect(p, 'a:out', 'b:x'),
    (p) => removeElements(p, ['b']),
    (p) => renameNode(p, 'a', 'fc'),
  ];
  edits.reduce((prev, edit) => {
    const next = edit(prev);
    const ops = diffOps(prev, next);
    assert.ok(ops.length > 0 && ops.every((o) => o.op !== 'replace_package'), JSON.stringify(ops));
    const { $editing: _a, ...wantLayout } = next.layout || {};
    const replayed = applyOps(prev, ops);
    assert.deepEqual(replayed.definitions, next.definitions);
    assert.deepEqual(replayed.layout, wantLayout);
    return next;
  }, pkg);
  assert.deepEqual(diffOps(pkg, setParam(pkg, 'a', 'out_features', 8)), [
    { op: 'set_param', definition: 'Model', node: 'a', param: 'out_features', value: 8 },
  ]);
  assert.deepEqual(diffOps(pkg, pkg), []);
  assert.equal(diffOps(pkg, { ...pkg, name: 'other' })[0].op, 'replace_package');
});

test('comment frames merge into the list once', () => {
  const list = { threads: [{ id: 't1', resolved: false }], open_count: 1, resolved_count: 0 };
  const added = mergeComment(list, 'added', { id: 't2', resolved: false });
  assert.equal(added.open_count, 2);
  assert.deepEqual(mergeComment(added, 'added', { id: 't2', resolved: false }), added);
  const resolved = mergeComment(added, 'resolved', { id: 't1', resolved: true });
  assert.equal(resolved.open_count, 1);
  assert.equal(resolved.resolved_count, 1);
  assert.equal(mergeComment(resolved, 'resolved', { id: 't1', resolved: true }).open_count, 1);
});
