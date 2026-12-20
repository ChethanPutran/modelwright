// The labeling workspace's side pane: the model's suggestion, the labelers and their agreement, shortcuts, export
// and saving the labels as a dataset version.
import { Avatar, Box, Button, ButtonBase } from '@mui/material';
import MeterRow from '../../components/ui/MeterRow';
import InspectorPane from '../../components/ui/InspectorPane';
import Can from '../../components/ui/Can.jsx';

const RATING_TONE = { poor: 'error.main', fair: 'warning.main', good: 'success.main', excellent: 'success.main' };
const AGREEMENT = { cohen_kappa: 'Agreement (Cohen’s κ)' };

const lab = { fontSize: 11, color: 'text.secondary' };
const sec = { fontSize: 11, fontWeight: 600, color: 'text.secondary' };
const stem = (name) => String(name || '').replace(/\.[^.]+$/, '');
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

const Section = ({ title, children, sx }) => (
  <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px', ...sx }}>
    <Box component="span" sx={sec}>{title}</Box>
    {children}
  </Box>
);

export default function SidePanel({ task, item, onExport, onSave, onDisagreements, busy }) {
  const s = item?.suggestion;
  const keys = task.classes.map((c) => c.key);
  const tools = (task.tools || []).filter((t) => task.tool_keys?.[t]).map((t) => `${task.tool_keys[t]} ${t}`);
  const shortcuts = [
    keys.length ? `${keys[0]}–${keys[keys.length - 1]} ${task.class_noun || 'class'}` : null,
    ...tools, 'S skip', '↵ submit', '⌘Z undo',
  ].filter(Boolean).join(' · ');
  return (
    <InspectorPane
      bodySx={{ lineHeight: 'normal' }}
      width={280}
      title={item ? stem(item.file_name) : '—'}
      actions={item && <Box component="span" sx={{ ...lab, lineHeight: 'normal' }}>{`${item.position.toLocaleString()} of ${item.total.toLocaleString()}`}</Box>}
    >
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', fontSize: 12 }}>
        {s && (
          <Section title="Model suggestion">
            <Box sx={{ p: '10px 12px', borderRadius: '8px', border: 1, borderColor: 'divider', bgcolor: 'background.paper', display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <Box sx={{ display: 'flex', alignItems: 'center' }}>
                <Box component="span" sx={{ fontWeight: 600, flexGrow: 1 }}>{s.label}</Box>
                <span>{s.confidence.toFixed(2)}</span>
              </Box>
              {s.scores.map((sc) => <MeterRow look="design" key={sc.label} label={sc.short_label || sc.label} value={sc.score} text={sc.score.toFixed(2)} />)}
              <Box component="span" sx={lab}>{s.reason}</Box>
            </Box>
          </Section>
        )}
        <Section title="Labelers">
          {task.labelers.map((l, i) => (
            <Box key={l.user_id} sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Avatar sx={{ width: 22, height: 22, fontSize: 10, fontWeight: 700, color: '#FFFFFF', bgcolor: (t) => t.palette.avatars[i % t.palette.avatars.length] }}>{l.initials}</Avatar>
              <Box component="span" sx={{ flexGrow: 1 }}>{l.name}</Box>
              <Box component="span" sx={lab}>{`${l.labelled.toLocaleString()} labelled`}</Box>
            </Box>
          ))}
          {task.agreement && (
            <Box sx={{ display: 'flex', justifyContent: 'space-between', pt: '4px' }}>
              <Box component="span" sx={lab}>{AGREEMENT[task.agreement.metric] || task.agreement.metric}</Box>
              <Box component="span" sx={{ color: RATING_TONE[task.agreement.rating] }}>{`● ${task.agreement.value.toFixed(2)} ${capital(task.agreement.rating)}`}</Box>
            </Box>
          )}
          <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
            <Box component="span" sx={lab}>Disagreements to review</Box>
            <ButtonBase disabled={!task.disagreements} onClick={onDisagreements} sx={{ fontFamily: 'inherit', fontSize: 12, lineHeight: 'normal' }}>{task.disagreements}</ButtonBase>
          </Box>
        </Section>
        <Section title="Shortcuts">
          <Box component="span" sx={lab}>{shortcuts}</Box>
        </Section>
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '8px', borderTop: 1, borderColor: 'divider', pt: '12px' }}>
          {task.export_formats.map((f) => (
            <Can action="write" what="export labels"><Button key={f.value} variant="outlined" disabled={busy} onClick={() => onExport(f.value)}>{`Export to ${f.label}…`}</Button></Can>
          ))}
          <Can action="write" what="save a dataset version"><Button variant="outlined" disabled={busy} onClick={onSave}>Save as Dataset Version</Button></Can>
        </Box>
      </Box>
    </InspectorPane>
  );
}
