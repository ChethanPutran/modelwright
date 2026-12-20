// The rotation policy field of the Secrets forms: whole days, or empty for the project default.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { policyText, rotationDays, rotationValid, MAX_ROTATION_DAYS } = await import('../src/pages/Secrets/rotation.js');

test('rotation days are whole numbers, empty is the project default', () => {
  assert.equal(rotationDays('90'), 90);
  assert.equal(rotationDays(''), null);
  assert.equal(rotationDays('9.5'), null);
  assert.equal(rotationDays('abc'), null);
});

test('a policy is valid when empty or from 1 to the maximum', () => {
  assert.ok(rotationValid('') && rotationValid(undefined) && rotationValid('1') && rotationValid(String(MAX_ROTATION_DAYS)));
  assert.ok(!rotationValid('0') && !rotationValid('-3') && !rotationValid(String(MAX_ROTATION_DAYS + 1)) && !rotationValid('x'));
});

test('the policy reads as a sentence', () => {
  assert.equal(policyText(1), 'every day');
  assert.equal(policyText(45), 'every 45 days');
});
