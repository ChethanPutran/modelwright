// The machines that run steps, one compact row each that opens the machine's page (D28): state, name, hardware and a
// summary. Live use, workers, history and the rename / remove actions are on that page.
import { Box, Typography } from '@mui/material';
import { ChevronRight } from '@mui/icons-material';
import { Link as RouterLink } from 'react-router-dom';
import { StatusDot } from '../../components/ui';
import { formatAgo } from '../../utils/format';
import { MACHINE_LABEL, MACHINE_TONE, hardwareText, machinePath, machineSummary } from './machineModel';

export default function MachineList({ machines }) {
  if (!machines.length) {
    return <Typography variant="body2" sx={{ color: 'text.secondary', px: 2, pb: 1.5 }}>No machines have reported yet.</Typography>;
  }
  return (
    <Box component="ul" aria-label="Machines" sx={{ listStyle: 'none', m: 0, px: 1, pb: 0.5 }}>
      {machines.map((m) => (
        <Box component="li" key={m.id}>
          <Box
            component={RouterLink}
            to={machinePath(m.id)}
            sx={{
              display: 'flex', flexWrap: { xs: 'wrap', sm: 'nowrap' }, alignItems: 'center', columnGap: 1.5, minHeight: 40, px: 1, py: { xs: '6px', sm: 0 }, borderRadius: '6px',
              textDecoration: 'none', color: 'text.primary', '&:hover': { bgcolor: 'action.hover' },
            }}
          >
            <StatusDot status={MACHINE_TONE[m.status] || m.status} label={MACHINE_LABEL[m.status] || m.status} sx={{ width: 76, flexShrink: 0 }} />
            <Box sx={{ minWidth: 0, flex: 1 }}>
              <Typography noWrap sx={{ fontSize: 13, fontWeight: 600 }}>
                {m.name}
                {m.local && <Box component="span" sx={{ ml: 1, fontSize: 12, fontWeight: 400, color: 'text.secondary' }}>this server</Box>}
                {m.registered === false && <Box component="span" sx={{ ml: 1, fontSize: 12, fontWeight: 400, color: 'warning.main' }}>not registered</Box>}
              </Typography>
              <Typography noWrap sx={{ fontSize: 12, color: 'text.secondary' }}>{hardwareText(m.hardware)}</Typography>
            </Box>
            {/* On a phone the summary goes on its own line under the hardware. */}
            <Typography noWrap sx={{ fontSize: 12, order: { xs: 1, sm: 0 }, flexBasis: { xs: '100%', sm: 'auto' }, pl: { xs: '88px', sm: 0 }, color: m.status === 'lost' ? 'error.main' : 'text.secondary' }}>
              {machineSummary(m, formatAgo)}
            </Typography>
            <ChevronRight aria-hidden sx={{ fontSize: 18, color: 'text.secondary' }} />
          </Box>
        </Box>
      ))}
    </Box>
  );
}
