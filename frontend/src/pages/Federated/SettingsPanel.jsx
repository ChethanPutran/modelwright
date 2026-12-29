// Federated settings in the side pane, as the backend's options describe them: aggregation methods, limits and
// privacy switches. Save appears once something changed.
import { useState } from 'react';
import { Box, Button, InputBase, Slider } from '@mui/material';
import ToggleSwitch from '../../components/ui/ToggleSwitch';
import SegmentedControl from '../../components/ui/SegmentedControl';
import InspectorPane from '../../components/ui/InspectorPane';
import { compactNumber } from '../../utils/format';

const sec = { fontSize: 12, fontWeight: 600, color: 'text.secondary' };
const lab = { fontSize: 12, color: 'text.secondary' };
const inp = {
  // The designs' .inp: 26 px plus its border.
  height: 28, border: 1, borderColor: 'line.frame', borderRadius: '5px', fontSize: 12, bgcolor: 'background.paper', boxSizing: 'border-box',
  '& input': { p: '0 8px', height: 26 },
};

const Field = ({ label, children, hint }) => (
  <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: 12 }}>
    <Box component="span" sx={sec}>{label}</Box>
    {children}
    {hint && <Box component="span" sx={lab}>{hint}</Box>}
  </Box>
);

export default function SettingsPanel({ job, options, busy, onSave }) {
  const [edit, setEdit] = useState(null);
  const s = edit ?? job.settings;
  const set = (patch) => setEdit({ ...s, ...patch });
  const lim = (k) => options.limits[k] || {};
  const toggleValue = (key) => (key === 'differential_privacy' ? s.differential_privacy.enabled : Boolean(s[key]));
  const setToggle = (key, on) => (key === 'differential_privacy'
    ? set({ differential_privacy: { ...s.differential_privacy, enabled: on } })
    : set({ [key]: on }));
  const total = job.sites.length;
  const sites = Math.round(total * s.client_fraction);
  const number = (key, label) => (
    <Field label={label}>
      <InputBase value={s[key]} onChange={(e) => set({ [key]: Number(e.target.value) })} sx={inp}
                 inputProps={{ inputMode: 'numeric', min: lim(key).min, max: lim(key).max, 'aria-label': label }} />
    </Field>
  );
  const dp = s.differential_privacy;
  return (
    <InspectorPane
      bodySx={{ lineHeight: 'normal' }}
      width={300}
      title="Federated settings"
      actions={edit && <Button size="small" disabled={busy} onClick={() => { onSave(s); setEdit(null); }}>Save</Button>}
    >
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '13px' }}>
        <Field label="Aggregation">
          <SegmentedControl variant="pill" ariaLabel="Aggregation" value={s.aggregation} onChange={(v) => set({ aggregation: v })}
                            options={options.aggregation.map((a) => ({ id: a.value, label: a.label, disabled: a.disabled }))} />
        </Field>
        {number('rounds', 'Rounds')}
        <Field label="Client fraction per round" hint={sites === total ? `All ${total} sites take part in every round` : `${sites} of ${total} sites take part in each round`}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Slider value={s.client_fraction} min={lim('client_fraction').min ?? 0} max={lim('client_fraction').max ?? 1}
                    step={lim('client_fraction').step ?? 0.1} onChange={(_, v) => set({ client_fraction: v })} aria-label="Client fraction"
                    sx={{ flexGrow: 1, height: 4, p: '6px 0 !important', '& .MuiSlider-rail': { bgcolor: 'line.control', opacity: 1 }, '& .MuiSlider-thumb': { width: 0, height: 0 }, '& .MuiSlider-track': { border: 0 } }} />
            <Box component="span" sx={{ ...inp, width: 52, flexShrink: 0, display: 'flex', alignItems: 'center', px: '8px' }}>{s.client_fraction.toFixed(1)}</Box>
          </Box>
        </Field>
        {number('local_epochs', 'Local epochs per round')}
        {options.privacy_toggles.map((t) => (
          <Box key={t.key} sx={{ display: 'flex', alignItems: 'flex-start', gap: '10px', fontSize: 12 }}>
            <ToggleSwitch flat checked={toggleValue(t.key)} label={t.label} onChange={(v) => setToggle(t.key, v)} />
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
              <Box component="span" sx={{ fontWeight: 600 }}>{t.label}</Box>
              <Box component="span" sx={lab}>{t.description}</Box>
            </Box>
          </Box>
        ))}
        {dp.enabled && (
          <Field label="Privacy budget ε" hint={job.epsilon_spent != null ? `Spent so far: ε ${job.epsilon_spent}` : undefined}>
            <Box sx={{ ...inp, display: 'flex', alignItems: 'center', px: '8px' }}>{`${dp.epsilon.toFixed(1)} · δ ${compactNumber(dp.delta)}`}</Box>
          </Field>
        )}
        <Box sx={{ p: '9px 11px', borderRadius: '8px', bgcolor: 'graph.noteBg', color: 'graph.noteText', fontSize: 12, lineHeight: 1.45 }}>
          Federated learning is not the same as distributed training: sites keep their own data and can drop out between rounds.
        </Box>
      </Box>
    </InspectorPane>
  );
}
