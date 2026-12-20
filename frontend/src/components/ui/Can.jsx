// <Can action="write" what="delete a run"><Button>Delete</Button></Can>
// Shows its child as it is when the role allows the action, otherwise disabled with a tooltip saying why
// ("Viewers cannot delete a run. It needs the Editor role or above."). `action` is one of the server's actions
// (read, write, run, deploy, admin). `platform` checks the platform role, for the workspace-wide screens (Team, Access,
// Compute). With `hide`, the child is left out instead.
import React from 'react';
import { Tooltip } from '@mui/material';
import usePermissions from '../../hooks/usePermissions.js';

export default function Can({ action, what, platform = false, hide = false, children }) {
  const { can, reason } = usePermissions();
  if (can(action, platform)) return children;
  if (hide) return null;
  const why = reason(action, what, platform);
  return React.Children.map(children, (child) => {
    if (!React.isValidElement(child)) return child;
    const disabled = React.cloneElement(child, { disabled: true, 'aria-disabled': true });
    // A menu item sits in a list the menu navigates: it takes the tooltip as its title instead of a wrapper.
    if (child.type?.muiName === 'MenuItem' || child.props.role === 'menuitem') {
      return React.cloneElement(disabled, { title: why });
    }
    return (
      <Tooltip title={why}>
        <span style={{ display: 'inline-flex' }} data-permission-denied={action}>{disabled}</span>
      </Tooltip>
    );
  });
}
