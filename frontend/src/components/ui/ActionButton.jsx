// A secondary action shown as an icon with a tooltip (Delete, Rename, Share, Export, Download...). Primary actions
// (Create, Save, Run) and dialog buttons (Cancel, Close) keep their words. The label names the action for the tooltip
// and for screen readers; a trailing "…" is not shown.
import { createElement } from 'react';
import { IconButton, Tooltip } from '@mui/material';

export default function ActionButton({ icon, label, color = 'default', disabled = false, sx, ...rest }) {
  const name = label.replace(/…$/, '');
  return (
    <Tooltip title={rest.title || name}>
      {/* the span lets a disabled button keep its tooltip */}
      <span style={{ display: 'inline-flex' }}>
        <IconButton aria-label={name} color={color} disabled={disabled} size="small"
          sx={{ border: 1, borderColor: 'divider', borderRadius: 2, width: 32, height: 32, flexShrink: 0, ...sx }} {...rest} title={undefined}>
          {createElement(icon, { fontSize: 'small' })}
        </IconButton>
      </span>
    </Tooltip>
  );
}
