import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formFromRepeat, markRepeated, newRepeatId, repeatFromForm, repeatProblem, withoutStep } from '../src/pages/Dashboard/components/builder/repeats.js';

const FIELDS = [{ key: 'name', default: 'Repeat' }, { key: 'max_rounds', default: 3 }, { key: 'best_mode', default: 'max' }];
const repeat = {
  id: 'repeat-1', name: 'Improve', steps: ['train', 'eval'], until: 'eval.metrics.accuracy >= 0.9', max_rounds: 4,
  carry: [{ source: 'train', kind: 'model', target: 'train', field: 'teacher_model' }],
  best: { value: 'eval.metrics.accuracy', mode: 'max', patience: 2 }, fail_when_unmet: true,
};

test('a repeat survives its form unchanged', () => {
  assert.deepEqual(repeatFromForm(formFromRepeat(FIELDS, repeat), repeat.id, repeat), repeat);
});

test('a new repeat starts from the defaults and says what it still needs', () => {
  const values = formFromRepeat(FIELDS, null);
  assert.equal(values.max_rounds, 3);
  assert.match(repeatProblem(values), /Choose the steps/);
  assert.match(repeatProblem({ ...values, steps: ['a'] }), /when to stop/);
  assert.equal(repeatProblem({ ...values, steps: ['a'], until: 'a.ok' }), null);
  assert.deepEqual(repeatFromForm({ ...values, steps: ['a'], until: ' a.ok ' }, 'r'), {
    id: 'r', name: 'Repeat', steps: ['a'], until: 'a.ok', max_rounds: 3, carry: [], best: null, fail_when_unmet: false,
  });
});

test('ids avoid steps and other repeats', () => {
  assert.equal(newRepeatId([{ id: 'repeat-1' }], [{ id: 'repeat-2' }]), 'repeat-3');
});

test('removing a step takes it out of its repeat', () => {
  assert.deepEqual(withoutStep([repeat], 'train')[0].steps, ['eval']);
  assert.deepEqual(withoutStep([repeat], 'train')[0].carry, []);
  assert.deepEqual(withoutStep([{ ...repeat, steps: ['train'] }], 'train'), []);
});

test('members of a repeat say so under their name', () => {
  const nodes = markRepeated([{ id: 'train', summary: 'LoRA' }, { id: 'ship', summary: null }], [repeat]);
  assert.equal(nodes[0].summary, '↻ Improve ≤ 4');
  assert.equal(markRepeated([{ id: 'train' }], [{ ...repeat, name: 'Until it is good' }])[0].summary, '↻ Until it is… ≤ 4');
  assert.equal(nodes[1].summary, null);
});
