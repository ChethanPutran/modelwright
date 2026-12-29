// A confusion matrix as a heat map (rows: true class, columns: predicted), as counts or row percentages.
// Optional: `shortLabels` for the headers, a controlled `mode` / `onModeChange` (to put the toggle elsewhere),
// `scale="steps"` (the evaluation report's six-step blue ramp by row share) or `scale="bands"` (the model page's five
// share bands), `columnLabels` (shorter column headers), `headAlign`, `cellRadius`, `cellHeight`, `labelWidth`, `caption`.
import { useState } from 'react';
import { Box, ToggleButton, ToggleButtonGroup, Tooltip, Typography } from '@mui/material';
import { alpha, useTheme } from '@mui/material/styles';

// The evaluation design's ramp (light mode); step 0 is an empty cell, steps 4 and 5 take white text.
const STEPS_LIGHT = ['#F5F9FF', '#DCEBFF', '#B3D3FF', '#7DB3FF', '#3D8BF0', '#0B5CC8'];
const STEPS_DARK_ALPHA = [0.06, 0.18, 0.32, 0.5, 0.72, 0.95];

// The model page's bands of row share (light mode): above 60 %, 30 %, 10 %, 2 %, else.
const BANDS_LIGHT = ['#0A4FA8', '#3E7FD6', '#9CC1F0', '#DCE9FA', '#F5F7FA'];
const bandOf = (share) => (share > 0.6 ? 0 : share > 0.3 ? 1 : share > 0.1 ? 2 : share > 0.02 ? 3 : 4);

const stepOf = (v, share) => (v === 0 ? 0 : Math.min(5, 1 + Math.floor(share * 5)));

export default function ConfusionMatrix({
  labels = [], matrix = [], showToggle = true, shortLabels, mode: controlledMode, onModeChange, scale = 'alpha',
  cellHeight = 30, labelWidth, caption = 'Rows: true class · columns: predicted.', columnLabels, headAlign = 'center', cellRadius = '4px',
}) {
  const theme = useTheme();
  const [ownMode, setOwnMode] = useState('counts');
  const mode = controlledMode || ownMode;
  const setMode = onModeChange || setOwnMode;
  const n = labels.length;
  if (!n) return (
    <Typography variant="body2" sx={{
      color: "text.secondary"
    }}>No confusion matrix.</Typography>
  );
  const names = shortLabels?.length === n ? shortLabels : labels;
  const heads = columnLabels?.length === n ? columnLabels : names;
  const cellLook = (v, share) => {
    if (scale === 'bands') {
      const k = bandOf(share);
      const bgcolor = theme.palette.mode === 'light' ? BANDS_LIGHT[k] : alpha(theme.palette.primary.main, [0.95, 0.7, 0.4, 0.18, 0.06][k]);
      return { bgcolor, color: k <= 1 ? '#FFFFFF' : 'text.primary' };
    }
    if (scale !== 'steps') {
      const strong = share > 0.45;
      return { bgcolor: alpha(theme.palette.info.main, 0.12 + 0.88 * share), color: strong ? 'info.contrastText' : 'text.primary' };
    }
    const k = stepOf(v, share);
    const bgcolor = theme.palette.mode === 'light' ? STEPS_LIGHT[k] : alpha(theme.palette.primary.main, STEPS_DARK_ALPHA[k]);
    return { bgcolor, color: k >= 4 ? '#FFFFFF' : 'text.primary' };
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      {showToggle && (
        <ToggleButtonGroup size="small" exclusive value={mode} onChange={(_, v) => v && setMode(v)}
                           sx={{ alignSelf: 'flex-end', '& .MuiToggleButton-root': { py: 0.125, px: 1, fontSize: 11 } }}>
          <ToggleButton value="counts">Counts</ToggleButton>
          <ToggleButton value="rows">Row %</ToggleButton>
        </ToggleButtonGroup>
      )}
      <Box role="table" aria-label="Confusion matrix"
           sx={{ display: 'grid', gridTemplateColumns: `${labelWidth ? `${labelWidth}px` : 'minmax(64px, auto)'} repeat(${n}, minmax(0, 1fr))`, gap: '2px', fontSize: 11 }}>
        <span />
        {heads.map((l, j) => (
          <Typography key={labels[j]} variant="caption" noWrap
                      sx={{ textAlign: headAlign, pb: headAlign === 'center' ? 0.25 : 0, lineHeight: 'normal' }} title={labels[j]}>{l}</Typography>
        ))}
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return [
            <Typography key={`h${labels[i]}`} variant="caption" noWrap sx={{ alignSelf: 'center', pr: 0.5, lineHeight: 'normal' }} title={labels[i]}>
              {names[i]}
            </Typography>,
            ...row.map((v, j) => {
              const share = v / total;
              return (
                <Tooltip key={`${labels[i]}-${labels[j]}`} title={`true ${labels[i]}, predicted ${labels[j]}: ${v} (${Math.round(share * 100)}%)`}>
                  <Box sx={{
                    height: cellHeight, display: 'flex', alignItems: 'center', justifyContent: 'center', borderRadius: cellRadius,
                    fontVariantNumeric: 'tabular-nums', ...cellLook(v, share),
                  }}>
                    {mode === 'counts' ? String(v) : `${Math.round(share * 100)}%`}
                  </Box>
                </Tooltip>
              );
            }),
          ];
        })}
      </Box>
      {caption && <Typography variant="caption" sx={{ lineHeight: 'normal' }}>{caption}</Typography>}
    </Box>
  );
}
