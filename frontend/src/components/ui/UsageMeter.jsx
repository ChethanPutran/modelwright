// A thin usage bar with its figure: blue, then amber from `warnAt` and red from `dangerAt` percent. A null value is
// shown as an empty track and a dash (not measured, or no such device).
import { Box, Tooltip, Typography } from '@mui/material';

export default function UsageMeter({ percent, label, tip, warnAt = 75, dangerAt = 90, labelWidth = 34, trackColor = 'action.hover', warnColor = 'warning.main' }) {
  const missing = percent === null || percent === undefined || Number.isNaN(percent);
  const value = missing ? 0 : Math.max(0, Math.min(100, percent));
  let color = 'primary.main';
  if (!missing && value >= dangerAt) color = 'error.main';
  else if (!missing && value >= warnAt) color = warnColor;
  const meter = (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75, minWidth: 0 }}>
      <Box sx={{ flexGrow: 1, height: 6, borderRadius: 3, bgcolor: trackColor, overflow: 'hidden' }}>
        <Box sx={{ width: `${value}%`, height: 6, borderRadius: 3, bgcolor: color }} />
      </Box>
      <Typography
        component="span"
        sx={{ fontSize: 12, width: labelWidth, flexShrink: 0, textAlign: 'right', color: !missing && value >= dangerAt ? 'error.main' : 'text.secondary', fontVariantNumeric: 'tabular-nums' }}
      >
        {missing ? '—' : (label ?? `${Math.round(value)}%`)}
      </Typography>
    </Box>
  );
  return tip ? <Tooltip title={tip}>{meter}</Tooltip> : meter;
}
