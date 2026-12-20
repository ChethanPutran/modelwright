// For controls that are not a single element a <Can> can wrap: the props to spread on them.
import usePermissions from './usePermissions.js';

export default function useGate(action, what, platform = false) {
  const { can, reason } = usePermissions();
  return can(action, platform) ? {} : { disabled: true, title: reason(action, what, platform) };
}
