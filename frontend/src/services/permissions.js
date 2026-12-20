// What the signed-in user may do in the open project (ISS-0231, ISS-0272). The answer comes from
// GET /auth/capabilities, which the server derives from the same role table it enforces, so the UI keeps no role
// table of its own. While the answer is loading, or when it cannot be fetched, nothing is disabled: the server still
// refuses what the role does not allow.

const listeners = new Set();
let state = { key: null, caps: null };

const emit = () => listeners.forEach((l) => l());

export const subscribe = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

export const getState = () => state;

export const setCapabilities = (key, caps) => {
  state = { key, caps };
  emit();
};

export const clearCapabilities = () => {
  state = { key: null, caps: null };
  emit();
};

// `platform`: the screen is workspace-wide (users, tokens, compute), so the platform role counts, not the project's.
export const isAllowed = (caps, action, platform = false) => {
  const table = platform ? caps?.platform_allowed : caps?.allowed;
  if (!table) return true;
  return table[action] !== false;
};

const plural = (label) => (label.endsWith('s') ? label : `${label}s`);

// "Viewers cannot delete a run. It needs the Editor role." `what` finishes the sentence; the labels come from the server.
export const refusalReason = (caps, action, what = 'change this', platform = false) => {
  if (isAllowed(caps, action, platform)) return '';
  const labels = caps.role_labels || {};
  const role = platform ? caps.platform_role : caps.project_role;
  const have = role ? labels[role] || role : 'People outside this project';
  const need = caps.required_role?.[action];
  const needLabel = need ? labels[need] || need : '';
  const subject = role ? plural(have) : have;
  return `${subject} cannot ${what}.${needLabel ? ` It needs the ${needLabel} role or above.` : ''}`;
};
