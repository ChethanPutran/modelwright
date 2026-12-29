// The "Workspace settings" list pane shared by the admin screens.
import LinkListPane from './ui/LinkListPane';
import usePermissions from '../hooks/usePermissions.js';
import { WORKSPACE_SETTINGS, WORKSPACE_SETTINGS_MORE, forRole } from '../navigation/sections';

export default function WorkspaceSettingsPane({ active }) {
  const admin = usePermissions().can('admin', true); // Compute and Preferences are for platform admins
  return (
    <LinkListPane title="Workspace settings" items={forRole(WORKSPACE_SETTINGS, admin)}
      moreItems={forRole(WORKSPACE_SETTINGS_MORE, admin)} activeId={active} />
  );
}
