// What a recipe needs, in the side pane: peak memory against the device, time, throughput, cost, parameters, which
// compute targets it fits on, and suggested changes (a click applies one to the form).
import { Alert, Box, ButtonBase, LinearProgress, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import InspectorPane from '../../components/ui/InspectorPane';

const VERDICT = {
  fits: { mark: '●', color: 'success.main' },
  fits_with_changes: { mark: '●', color: 'success.main' },
  does_not_fit: { mark: '✕', color: 'error.main' },
  too_slow: { mark: '✕', color: 'error.main' },
};
const BASIS = { dry_run: 'from a dry-run batch', formula: 'rough figure from a formula' };
const BREAKDOWN = ['weights', 'optimizer', 'activations', 'workspace'];

const lab = { fontSize: 11, color: 'text.secondary' };
const sec = { fontSize: 11, fontWeight: 600, color: 'text.secondary' };
const millions = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n.toLocaleString());

export default function EstimatePanel({ estimate, loading, error, onApply }) {
  const e = estimate;
  const share = e?.device_memory_gb ? Math.min(1, e.peak_memory_gb / e.device_memory_gb) : 0;
  return (
    <InspectorPane width={280} bodySx={{ lineHeight: 'normal' }} title="Estimate" actions={e && <Box component="span" sx={{ ...lab, lineHeight: 'normal' }}>{BASIS[e.basis]}</Box>}>
      {loading && <LinearProgress sx={{ height: 2, mb: 1 }} />}
      {error && <Alert severity="warning">{error}</Alert>}
      {e && e.peak_memory_gb == null && (
        <Alert severity="info">Nothing to estimate yet: link a model graph and a dataset to this recipe to see memory, time and where it fits.</Alert>
      )}
      {e && e.peak_memory_gb != null && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', fontSize: 12 }}>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
              <Box component="span" sx={sec}>{`Peak ${e.memory_label || 'memory'}`}</Box>
              <span><b>{`${e.peak_memory_gb} GB`}</b>{e.device_memory_gb ? ` of ${e.device_memory_gb} GB` : ''}</span>
            </Box>
            <Box sx={{ height: 8, borderRadius: '4px', bgcolor: 'divider' }}>
              <Box sx={{ width: `${Math.round(share * 100)}%`, height: 8, borderRadius: '4px', bgcolor: share >= 1 ? 'error.main' : 'primary.main' }} />
            </Box>
            <Box component="span" sx={lab}>
              {`${BREAKDOWN.filter((k) => e.memory_breakdown_gb[k] != null).map((k) => `${k} ${e.memory_breakdown_gb[k]}`).join(' · ')} GB`}
            </Box>
          </Box>
          <Box sx={{ display: 'grid', gridTemplateColumns: '1fr auto', gap: '6px 10px' }}>
            {e.minutes_per_run != null && <><Box component="span" sx={lab}>Time per run</Box><span>{`≈ ${Math.round(e.minutes_per_run)} min`}</span></>}
            {e.throughput && <><Box component="span" sx={lab}>Throughput</Box><span>{`≈ ${e.throughput.value.toLocaleString()} ${e.throughput.unit}`}</span></>}
            {e.cost && (
              <>
                <Box component="span" sx={lab}>Cost</Box>
                <span>{`≈ ${e.cost.amount.toLocaleString('en-US', { style: 'currency', currency: e.cost.currency })} (${e.cost.basis})`}</span>
              </>
            )}
            <Box component="span" sx={lab}>Parameters</Box>
            <span>{`${millions(e.parameters.total)}${e.parameters.trainable === e.parameters.total ? ', all trainable' : `, ${millions(e.parameters.trainable)} trainable`}`}</span>
          </Box>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <Box component="span" sx={sec}>Fits on</Box>
            {e.fits.map((f) => (
              <Box key={f.compute_target_id} sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Box component="span" sx={{ color: VERDICT[f.verdict].color, width: 12 }}>{VERDICT[f.verdict].mark}</Box>
                <Box component="span" sx={{ flexGrow: 1 }}>{f.label}</Box>
                <Box component="span" sx={lab}>{f.estimated_minutes != null ? `${Math.round(f.estimated_minutes)} min` : f.note}</Box>
              </Box>
            ))}
          </Box>
          {onApply && e.suggestions.map((s) => (
            <ButtonBase key={s.text} onClick={() => onApply(s.settings_patch)} title="Apply this change to the form"
                        sx={{ display: 'block', textAlign: 'left', fontFamily: 'inherit', p: '10px 12px', borderRadius: '8px', bgcolor: 'background.tint', color: 'info.main', lineHeight: 1.45, fontSize: 12 }}>
              {s.text}
            </ButtonBase>
          ))}
          <Link component={RouterLink} to="/compute" underline="none" sx={{ fontSize: 12, color: 'primary.dark' }}>Open compute</Link>
        </Box>
      )}
    </InspectorPane>
  );
}
