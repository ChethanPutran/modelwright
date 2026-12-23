// The Deployments screen's key rows and Stop/Start choice (D26 §5).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const f = await import('../src/pages/Deployments/keys.js');

const NOW = Date.parse('2026-12-22T10:00:00Z');
const key = { prefix: 'mw_Qx3k', user_name: 'Alice', state: 'active', expires_at: '2027-01-03T10:00:00Z', rate_limit_per_minute: 120, last_used_at: '2026-12-22T09:57:00Z' };

test('a key row shows its prefix, owner, expiry, limit and last use', () => {
  assert.equal(f.keyLine(key, NOW), 'mw_Qx3k… · Alice · expires in 12 days · 120/min · last used 3 min ago');
  assert.equal(f.keyLine({ ...key, expires_at: null, rate_limit_per_minute: null, last_used_at: null }, NOW), 'mw_Qx3k… · Alice · never used');
  assert.match(f.keyLine({ ...key, state: 'revoked' }, NOW), /revoked/);
  assert.match(f.keyLine({ ...key, state: 'expired' }, NOW), /expired/);
  assert.match(f.keyLine({ ...key, expires_at: '2026-12-22T20:00:00Z' }, NOW), /expires within a day/);
});

test('Stop is for a running Docker or Kubernetes deployment, Start for a stopped one, nothing elsewhere', () => {
  assert.equal(f.stopStart({ target: 'docker', status: 'healthy' }), 'stop');
  assert.equal(f.stopStart({ target: 'docker', status: 'degraded' }), 'stop');
  assert.equal(f.stopStart({ target: 'docker', status: 'stopped' }), 'start');
  assert.equal(f.stopStart({ target: 'docker', status: 'failed' }), null);
  assert.equal(f.stopStart({ target: 'docker', status: 'starting' }), null);
  assert.equal(f.stopStart({ target: 'kubernetes', status: 'stopped' }), 'start');
  assert.equal(f.stopStart({ target: 'kubernetes', status: 'healthy' }), 'stop');
  assert.equal(f.stopStart({ target: 'kubernetes', status: 'unknown' }), null);
  assert.equal(f.stopStart({ target: 'aws_sagemaker', status: 'healthy' }), null);
});
