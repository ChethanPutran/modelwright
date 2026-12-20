// The caller's permissions in the open project. `can(action)` is true until the server says otherwise.
import { useCallback, useEffect, useSyncExternalStore } from 'react';
import { apiService } from '../services/api.jsx';
import { getToken } from '../services/auth.js';
import { getProjectId } from '../services/project.js';
import { getState, isAllowed, refusalReason, setCapabilities, subscribe } from '../services/permissions.js';

const currentKey = () => `${getProjectId()}|${getToken()}`;
let inflight = null;

function refresh() {
  const key = currentKey();
  if (getState().key === key || inflight === key) return;
  inflight = key;
  apiService
    .getCapabilities()
    .then((caps) => setCapabilities(key, caps))
    .catch(() => setCapabilities(key, null)) // unreachable or refused: leave everything enabled, the server decides
    .finally(() => { if (inflight === key) inflight = null; });
}

export function usePermissions() {
  const { key, caps } = useSyncExternalStore(subscribe, getState);
  const stale = key !== currentKey();
  useEffect(refresh);
  const live = stale ? null : caps;
  const can = useCallback((action, platform) => isAllowed(live, action, platform), [live]);
  const reason = useCallback((action, what, platform) => refusalReason(live, action, what, platform), [live]);
  return { can, reason, capabilities: live, loading: stale };
}

export default usePermissions;
