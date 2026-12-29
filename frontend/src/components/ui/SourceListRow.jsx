// One row of a macOS-style source list: the app sidebar and the Settings section list. `icon` is an icon component, or
// the name of a design icon (components/ui/designIcons), drawn as in the designs. `height`, `iconColor` and `iconSx` fit
// the rows of the projects home sidebar (30 px, grey or blue icons with square line ends). `tourTarget` marks the row for the product tour.
// `nested` indents a page that belongs to the row above.
import { ListItemButton, ListItemIcon, ListItemText, Typography } from '@mui/material';
import DesignIcon from './DesignIcon';
import { DESIGN_ICONS } from './designIcons';

export default function SourceListRow({ icon, label, active, onClick, current = 'page', count, height = 27, iconColor = 'primary.main', iconSx, tourTarget, nested = false }) {
  const Icon = icon;
  return (
    <ListItemButton
      selected={active}
      onClick={onClick}
      data-tour={tourTarget}
      aria-current={active ? current : undefined}
      sx={{
        height,
        px: 1.25,
        pl: nested ? '33px' : 1.25,
        flex: `0 0 ${height}px`,
        '&.Mui-selected, &.Mui-selected:hover': { bgcolor: 'primary.fill', color: 'primary.contrastText' },
      }}
    >
      <ListItemIcon sx={{ minWidth: 23, color: active ? 'inherit' : iconColor }}>
        {typeof icon === 'string' ? <DesignIcon name={icon} size={15} sx={iconSx} /> : <Icon sx={{ fontSize: 16 }} />}
      </ListItemIcon>
      <ListItemText primary={label} sx={{ my: 0 }} slotProps={{ primary: { noWrap: true, sx: { fontSize: 13, lineHeight: 'normal' } } }} />
      {count != null && (
        <Typography
          component="span"
          sx={{ fontSize: 12, lineHeight: 'normal', color: active ? 'inherit' : 'text.secondary', ml: 1 }}
        >
          {count}
        </Typography>
      )}
    </ListItemButton>
  );
}
