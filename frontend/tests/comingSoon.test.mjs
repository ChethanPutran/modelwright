// The three deferred features show "coming soon" and the API client no longer answers a planned 501 with example data.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');

test('the API client does not build responses from contract examples', () => {
  const api = read('../src/services/api.jsx');
  assert.ok(!api.includes('contractExample'));
  assert.ok(!api.includes('isPlannedResponse'));
});

test('federated, plugins and classroom routes show coming soon', () => {
  const app = read('../src/App.jsx');
  for (const path of ['/federated', '/plugins', '/classroom']) {
    assert.match(app, new RegExp(`path="${path}" element=\\{<ComingSoon `));
  }
});

test('the assistant view is the real panel, no longer coming soon', () => {
  const views = read('../src/pages/ModelStudio/components/studioViews.js');
  assert.match(views, /View: AssistantPanel/);
  assert.ok(!views.includes('AssistantPlanned'));
});
