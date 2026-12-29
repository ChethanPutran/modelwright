// A screen's heading under the window toolbar: an optional way back (breadcrumb), the title, a subtitle line and an
// optional status on the right. Actions go in the toolbar (<ToolbarActions>), not here.
import { Box, Link, Typography } from '@mui/material';
import { ChevronRight } from '@mui/icons-material';
import { Link as RouterLink } from 'react-router-dom';

export default function ScreenHeader({ back, title, subtitle, status, children }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 0 }}>
      {back && (
        <>
          <Link component={RouterLink} to={back.to} underline="hover" sx={{ fontSize: 12, whiteSpace: 'nowrap' }}>
            {back.label}
          </Link>
          <ChevronRight sx={{ fontSize: 16, color: 'text.disabled' }} />
        </>
      )}
      <Box sx={{ minWidth: 0, flexGrow: 1 }}>
        <Typography component="h2" sx={{ fontSize: 15, fontWeight: 600, lineHeight: 1.3 }} noWrap>{title}</Typography>
        {subtitle && <Typography variant="caption" component="div" noWrap sx={{
          color: "text.secondary"
        }}>{subtitle}</Typography>}
      </Box>
      {status}
      {children}
    </Box>
  );
}
