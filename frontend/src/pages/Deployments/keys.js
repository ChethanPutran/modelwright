// Pure helpers of the keys dialog and the Stop/Start button (D26 §5), apart from format.js so they are unit tested.
import { sinceText } from '../../utils/metricFormat.js';

/** The key list row's second line: "mw_Qx3k… · Alice · expires in 12 days · last used 3 min ago". */
export function keyLine(key, now = Date.now()) {
  const when = (iso) => (iso ? new Date(iso).getTime() : NaN);
  const parts = [`${key.prefix}…`, key.user_name];
  if (key.state === 'revoked') parts.push('revoked');
  else if (key.state === 'expired') parts.push('expired');
  else if (!Number.isNaN(when(key.expires_at))) {
    const days = Math.ceil((when(key.expires_at) - now) / 86400000);
    parts.push(days <= 1 ? 'expires within a day' : `expires in ${days} days`);
  }
  if (key.rate_limit_per_minute) parts.push(`${key.rate_limit_per_minute}/min`);
  parts.push(key.last_used_at ? `last used ${sinceText(key.last_used_at, now)} ago` : 'never used');
  return parts.join(' · ');
}

/** Stop is offered on a running Docker or Kubernetes deployment, Start on a stopped one. A Kubernetes deployment's
 * status comes from its pods in the detail; 'unknown' (pods not listed, or manifests never applied) offers neither. */
export const stopStart = (s) => {
  if (s.target !== 'docker' && s.target !== 'kubernetes') return null;
  if (s.status === 'stopped') return 'start';
  if (s.status === 'failed' || s.status === 'starting' || (s.target === 'kubernetes' && s.status === 'unknown')) return null;
  return 'stop';
};
