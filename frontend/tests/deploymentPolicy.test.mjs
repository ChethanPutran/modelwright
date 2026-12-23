// The Access dialog's fields, values and changes (D26 §5, ISS-0552).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const f = await import('../src/pages/Deployments/policy.js');

const policy = {
  rate_limit_per_minute: 60, max_body_mb: 10, cors_origins: ['https://a.test'],
  store_inputs: false, store_inputs_sample_rate: 0.1, store_inputs_retention_days: 30,
};
const catalog = {
  stages: [{
    id: 'deployment',
    fields: [{ key: 'deployment_target' }, { key: 'replicas' }],
    advancedFields: [
      { key: 'rate_limit_per_minute', showWhen: { deployment_target: ['local'] } },
      { key: 'cors_origins' },
      { key: 'store_inputs' },
      { key: 'store_inputs_sample_rate', showWhen: { deployment_target: ['local'], store_inputs: [true] } },
    ],
  }],
};

test('the fields are the deployment stage fields the server names, shown by the policy settings they depend on', () => {
  const fields = f.policyFields(catalog, policy);
  assert.deepEqual(fields.map((x) => x.key), ['rate_limit_per_minute', 'cors_origins', 'store_inputs', 'store_inputs_sample_rate']);
  const shown = (values) => fields.filter((x) => f.policyFieldShown(x, values)).map((x) => x.key);
  assert.ok(!shown(policy).includes('store_inputs_sample_rate'));
  assert.ok(shown({ ...policy, store_inputs: true }).includes('store_inputs_sample_rate'));
  assert.deepEqual(f.policyFields(null, policy), []);
});

test('only what changed is sent; the origins are one line in the form and a list to the server', () => {
  const values = f.policyValues(policy);
  assert.equal(values.cors_origins, 'https://a.test');
  assert.deepEqual(f.policyChanges(policy, values), {});
  assert.deepEqual(f.policyChanges(policy, { ...values, rate_limit_per_minute: 120, max_body_mb: null }), { rate_limit_per_minute: 120 });
  assert.deepEqual(f.policyChanges(policy, { ...values, cors_origins: 'https://a.test, https://b.test ' }), { cors_origins: ['https://a.test', 'https://b.test'] });
  assert.deepEqual(f.policyChanges(policy, { ...values, cors_origins: '' }), { cors_origins: [] });  // cleared
  assert.deepEqual(f.policyChanges(policy, { ...values, store_inputs: true }), { store_inputs: true });
});
