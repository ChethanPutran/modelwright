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

test('plugins still show coming soon; federated and classroom are the real pages', () => {
  const app = read('../src/App.jsx');
  assert.match(app, /path="\/plugins" element=\{<ComingSoon /);
  assert.match(app, /path="\/federated" element=\{<Federated \/>\}/);
  assert.match(app, /path="\/classroom" element=\{<Classroom \/>\}/);
});

test('the assistant view is the real panel, no longer coming soon', () => {
  const views = read('../src/pages/ModelStudio/components/studioViews.js');
  assert.match(views, /View: AssistantPanel/);
  assert.ok(!views.includes('AssistantPlanned'));
});
