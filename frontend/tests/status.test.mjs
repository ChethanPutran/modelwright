// One status mapping for every status indicator (StatusDot).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { isJobControllable, isJobPaused, jobDisplayStatus, statusLabel, statusTone } = await import('../src/components/ui/status.js');

test('statuses map to the theme tones', () => {
  assert.equal(statusTone('completed'), 'success');
  assert.equal(statusTone('RUNNING'), 'info');
  assert.equal(statusTone('cancelled'), 'warning');
  assert.equal(statusTone('paused'), 'warning');
  assert.equal(statusTone('failed'), 'error');
  assert.equal(statusTone('pending'), 'neutral');
  assert.equal(statusTone(undefined), 'neutral');
  assert.equal(statusTone('something-new'), 'neutral');
});

test('labels are readable', () => {
  assert.equal(statusLabel('running'), 'Running');
  assert.equal(statusLabel('not_started'), 'Not started');
  assert.equal(statusLabel(''), 'Pending');
});

test('a paused running job shows as paused', () => {
  assert.equal(jobDisplayStatus({ status: 'running', control: 'paused' }), 'paused');
  assert.equal(jobDisplayStatus({ status: 'completed', control: 'paused' }), 'completed');
  assert.equal(jobDisplayStatus({ status: 'running' }), 'running');
});

test('a held background job (status paused) can still be resumed or stopped', () => {
  assert.equal(isJobControllable({ status: 'paused' }), true);
  assert.equal(isJobPaused({ status: 'paused' }), true);
  assert.equal(isJobPaused({ status: 'running', control: 'paused' }), true);
  assert.equal(isJobPaused({ status: 'running' }), false);
  assert.equal(isJobControllable({ status: 'completed' }), false);
});
