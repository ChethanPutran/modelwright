// A registered model's versions: stage, the run that produced it, headline metrics, size and age.
import { Box, Typography } from '@mui/material';
import RowName from '../../components/ui/RowName';
import { scrollRowsSx } from '../../components/ui/tableStyles';
import Pill from '../../components/ui/Pill';
import { stateTone } from '../../components/ui/stateTone';
import { statusLabel } from '../../components/ui/status';
import { formatBytes, formatDay } from '../../utils/format';
import { formatMetric, keyLabel } from '../../utils/metricFormat';

const fromText = (v) => {
  const run = v.source?.run_number ? `Run #${v.source.run_number}` : v.source?.step_name;
  const parts = [run, v.stage === 'training' ? 'in progress' : v.description].filter(Boolean);
  return parts.length ? parts.join(' · ') : '—';
};

// The design's grid: fixed columns for version, stage, metrics, size and date; the run column takes the rest.
const columns = (metricCount) => `70px 120px 1fr ${Array(metricCount).fill('90px').join(' ')} 90px 120px`;
const rowSx = (cols) => ({ display: 'grid', gridTemplateColumns: cols, alignItems: 'center', lineHeight: 'normal' });

export default function VersionTable({ versions, selected, onSelect, metricLabels = {} }) {
  if (!versions.length) {
    return (
      <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>No versions yet.</Typography>
    );
  }
  const metricKeys = [...new Set(versions.flatMap((v) => Object.keys(v.metrics || {})))];
  const provisional = versions.some((v) => v.metrics_provisional);
  const cols = columns(metricKeys.length);
  return (
    <>
      <Box role="table" aria-label="Versions" sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', ...scrollRowsSx(562 + 90 * metricKeys.length) }}>
        <Box role="row" sx={{ ...rowSx(cols), p: '8px 16px', fontSize: 12, fontWeight: 600, color: 'text.secondary', bgcolor: 'background.subtle', borderBottom: 1, borderColor: 'divider' }}>
          <span>Version</span><span>Stage</span><span>From</span>
          {metricKeys.map((k) => <span key={k}>{metricLabels[k] || keyLabel(k)}</span>)}
          <span>Size</span><span>Created</span>
        </Box>
        {versions.map((v, i) => (
          <Box role="row" key={v.version} onClick={() => onSelect(v.version)} aria-selected={v.version === selected}
               sx={{
                 ...rowSx(cols), p: '9px 16px', fontSize: 12, cursor: 'pointer',
                 borderBottom: i === versions.length - 1 ? 0 : 1, borderColor: 'background.rowLine',
                 bgcolor: v.version === selected ? 'home.unreadTint' : 'transparent',
               }}>
            <b><RowName aria-pressed={v.version === selected} onClick={() => onSelect(v.version)}>{`v${v.version}`}</RowName></b>
            <span>{v.stage ? <Pill inline tone={stateTone(v.stage)} label={statusLabel(v.stage)} /> : '—'}</span>
            <span>{fromText(v)}</span>
            {metricKeys.map((k) => (
              <span key={k}>{v.metrics?.[k] === undefined ? '—' : `${formatMetric(v.metrics[k])}${v.metrics_provisional ? '*' : ''}`}</span>
            ))}
            <span>{formatBytes(v.size_bytes, 'MB')}</span>
            <Box component="span" sx={{ color: 'text.secondary' }}>{formatDay(v.created_at) || '—'}</Box>
          </Box>
        ))}
      </Box>
      {provisional && (
        <Typography component="span" sx={{ fontSize: 12, color: 'text.secondary', mt: '-8px', lineHeight: 'normal' }}>
          * validation accuracy so far; final metrics come from the Evaluate step.
        </Typography>
      )}
    </>
  );
}
