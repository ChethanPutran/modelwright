// The permission rules the UI follows come from the server's answer; the module only reads it (ISS-0231, ISS-0272).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { isAllowed, refusalReason, setCapabilities, getState, clearCapabilities } = await import(
  '../src/services/permissions.js'
);

const viewer = {
  project_role: 'viewer',
  allowed: { read: true, write: false, run: false, deploy: false, admin: false },
  required_role: { read: 'viewer', write: 'developer', run: 'developer', deploy: 'maintainer', admin: 'admin' },
  role_labels: { viewer: 'Viewer', developer: 'Editor', maintainer: 'Maintainer', admin: 'Owner' },
};

test('everything is allowed until the server has answered', () => {
  assert.equal(isAllowed(null, 'write'), true);
  assert.equal(refusalReason(null, 'write'), '');
});

test('a viewer may read and nothing else', () => {
  assert.equal(isAllowed(viewer, 'read'), true);
  for (const a of ['write', 'run', 'deploy', 'admin']) assert.equal(isAllowed(viewer, a), false, a);
});

test('the reason names the role and what it needs, with labels from the server', () => {
  assert.equal(
    refusalReason(viewer, 'write', 'delete a run'),
    'Viewers cannot delete a run. It needs the Editor role or above.',
  );
  assert.match(refusalReason(viewer, 'deploy', 'deploy a model'), /Maintainer role/);
  assert.equal(refusalReason(viewer, 'read'), '');
});

test('a caller outside the project is refused with a reason of its own', () => {
  const outsider = { ...viewer, project_role: null, allowed: { read: false, write: false } };
  assert.match(refusalReason(outsider, 'read', 'open this'), /^People outside this project cannot open this/);
});

test('an unknown action is not disabled (the server decides)', () => {
  assert.equal(isAllowed(viewer, 'something-new'), true);
});

test('the store keeps the answer for the user and project it was asked for', () => {
  setCapabilities('default|tok', viewer);
  assert.equal(getState().key, 'default|tok');
  clearCapabilities();
  assert.equal(getState().caps, null);
});
