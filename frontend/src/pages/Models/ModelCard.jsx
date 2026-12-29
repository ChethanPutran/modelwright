// Model card of a version (d21 "ModelCard"): editable narrative sections, training data, metrics by slice, key
// facts and a usage snippet; edit, export as PDF, share, and links to lineage and the evaluation report.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Link, TextField } from '@mui/material';
import { Link as RouterLink, useParams } from 'react-router-dom';
import { Dot, ToolbarActions } from '../../components/ui';
import { COMPACT_TABLE_SX } from '../../components/ui/tableStyles';
import { MONO_STACK } from '../../components/Theme';
import PageHeading from '../../components/ui/PageHeading';
import SliceTable from '../../components/ui/SliceTable';
import { stateTone } from '../../components/ui/stateTone';
import { TONE_COLOR, statusLabel } from '../../components/ui/status';
import { useApiData } from '../../hooks/useApiData';
import { runAction, errorText, PLANNED_ACTION_TEXT } from '../../utils/plannedAction';
import { saveBlob } from '../../utils/download';
import { keyLabel } from '../../utils/metricFormat';
import { getModelCard, modelCardPdf, saveModelCard } from './api';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { EditOutlined } from '@mui/icons-material';

const shortDate = (iso) => (iso ? new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) : '');

// The design's document: 15 px section headings, 13 px paragraphs at line-height 1.55.
const Section = ({ title, children }) => (
  <Box>
    <Box component="h2" sx={{ fontSize: 15, fontWeight: 700, m: '0 0 6px', lineHeight: 'normal' }}>{title}</Box>
    {children}
  </Box>
);

const Text = ({ children }) => (
  <Box component="p" sx={{ m: '0 0 4px', fontSize: 13, lineHeight: 1.55, whiteSpace: 'pre-wrap' }}>{children}</Box>
);
const LINK = { color: 'primary.dark', textDecoration: 'none' };

// The editable sections: (key, title, multiline list?) in the card's reading order.
const EDITABLE = [
  ['summary', 'Summary'],
  ['intended_use', 'Intended use'],
  ['out_of_scope', 'Out-of-scope uses (one per line)', true],
  ['limitations', 'Limitations and risks'],
  ['ethical_considerations', 'Ethical considerations'],
  ['licence', 'Licence'],
];

function Editor({ card, onCancel, onSaved }) {
  const [draft, setDraft] = useState(() => ({
    ...card.sections, out_of_scope: card.sections.out_of_scope.join('\n'), notes: card.training_data?.notes || '',
  }));
  const [error, setError] = useState(null);
  const save = async () => {
    const sections = { ...draft, out_of_scope: draft.out_of_scope.split('\n').map((l) => l.trim()).filter(Boolean) };
    delete sections.notes;
    const result = await runAction(
      () => saveModelCard(card.model_name, card.version, { sections, training_data_notes: draft.notes || null }), 'Model card saved.',
    );
    if (result.severity === 'error') setError(result.text);
    else onSaved(result);
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.75 }}>
      {error && <Alert severity="error">{error}</Alert>}
      {EDITABLE.map(([key, label]) => (
        <TextField key={key} label={label} multiline minRows={key === 'summary' || key === 'licence' ? 1 : 3} size="small"
                   value={draft[key]} onChange={(e) => setDraft((d) => ({ ...d, [key]: e.target.value }))} />
      ))}
      {card.training_data && (
        <TextField label="Training data notes" multiline minRows={2} size="small" value={draft.notes}
                   onChange={(e) => setDraft((d) => ({ ...d, notes: e.target.value }))} />
      )}
      <Box sx={{ display: 'flex', gap: 1, justifyContent: 'flex-end' }}>
        <Button onClick={onCancel}>Cancel</Button>
        <Can action="write" what="save the model card"><Button variant="contained" onClick={save}>Save</Button></Can>
      </Box>
    </Box>
  );
}

export default function ModelCard() {
  const { modelName, version } = useParams();
  const [editing, setEditing] = useState(false);
  const [notice, setNotice] = useState(null);
  const loader = useCallback(() => getModelCard(modelName, version), [modelName, version]);
  const { data: card, error, reload } = useApiData(loader);

  const exportPdf = async () => {
    try {
      saveBlob(await modelCardPdf(modelName, version), `${modelName}-v${version}-card.pdf`);
    } catch (err) {
      setNotice(err?.httpStatus === 501 ? { severity: 'info', text: PLANNED_ACTION_TEXT } : { severity: 'error', text: errorText(err) });
    }
  };
  const share = () => {
    navigator.clipboard?.writeText(window.location.href);
    setNotice({ severity: 'success', text: 'Link to this model card copied.' });
  };

  const td = card?.training_data;
  return (
    // The design's page padding is 14 px x 24 px, against the shell's 18 px x 20 px.
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, mt: '-4px', px: '4px', lineHeight: 'normal' }}>
      <ToolbarActions>
        {card?.stage && (
          <Box component="span" sx={{ fontSize: 12, color: TONE_COLOR[stateTone(card.stage)] }}>
            <Dot color={TONE_COLOR[stateTone(card.stage)]} />{statusLabel(card.stage)}
          </Box>
        )}
        <Can action="write" what="edit the model card"><ActionButton icon={EditOutlined} label="Edit" disabled={!card || editing} onClick={() => setEditing(true)}/></Can>
        <Button variant="outlined" onClick={exportPdf}>Export PDF</Button>
        <Button variant="contained" onClick={share}>Share…</Button>
      </ToolbarActions>
      <PageHeading title={`Model card · ${modelName} v${version}`} subtitle={`Models › ${modelName} › v${version}`} />
      {error && <Alert severity="error">{error}</Alert>}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
      {card && (
        <Box sx={{ display: 'flex', gap: 3, alignItems: 'flex-start', flexWrap: { xs: 'wrap', md: 'nowrap' } }}>
          <Box component="article" sx={{ flex: { xs: '1 1 100%', md: '1 1 0' }, minWidth: 0, display: 'flex', flexDirection: 'column', gap: '11px' }}>
            {/* 16 px: the design's page font size, which sets the height of the summary line. */}
            <Box sx={{ fontSize: 16 }}>
              <Box sx={{ fontSize: 'clamp(1.25rem, 1rem + 0.8vw, 1.5rem)', fontWeight: 700 }}>{`${card.model_name} v${card.version}`}</Box>
              <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>
                {`${card.sections.summary}${card.updated_at ? ` · updated ${shortDate(card.updated_at)}${card.updated_by ? ` by ${card.updated_by}` : ''}` : ''}`}
              </Box>
            </Box>
            {editing ? (
              <Editor card={card} onCancel={() => setEditing(false)}
                      onSaved={(n) => { setNotice(n); setEditing(false); reload(); }} />
            ) : (
              <>
                <Section title="Intended use"><Text>{card.sections.intended_use}</Text></Section>
                <Section title="Out-of-scope uses">
                  <Box component="ul" sx={{ m: 0, pl: '18px', fontSize: 13, lineHeight: 1.6 }}>
                    {card.sections.out_of_scope.map((line) => <li key={line}>{line}</li>)}
                  </Box>
                </Section>
                {td && (
                  <Section title="Training data">
                    <Text>
                      <Link component={RouterLink} to="/datasets" sx={LINK}>{td.dataset_name}</Link>
                      {`: ${td.samples.toLocaleString('en-US')} ${td.sample_unit || 'samples'}${td.sample_note ? ` ${td.sample_note}` : ''}, split ${td.split}.${td.notes ? ` ${td.notes}` : ''}`}
                    </Text>
                  </Section>
                )}
                <Section title="Metrics by slice">
                  <SliceTable slices={card.slices} labels={card.metric_labels} showDelta={false} statusAs="text"
                              samplesLabel={keyLabel(td?.sample_unit || 'samples')} sx={COMPACT_TABLE_SX} />
                </Section>
                <Section title="Limitations and risks"><Text>{card.sections.limitations}</Text></Section>
                <Section title="Ethical considerations"><Text>{card.sections.ethical_considerations}</Text></Section>
                {Object.keys(card.usage || {}).length > 0 && (
                  <Section title="How to use">
                    <Box component="pre" sx={{
                      m: 0, p: '10px 12px', bgcolor: 'background.subtle', borderRadius: '8px', whiteSpace: 'pre-wrap',
                      fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55,
                    }}>{Object.values(card.usage)[0]}</Box>
                  </Section>
                )}
              </>
            )}
          </Box>
          <Box component="aside" aria-label="Key facts" sx={{
            flex: { xs: '1 1 100%', md: '0 0 250px' }, boxSizing: { xs: 'border-box', md: 'content-box' }, minWidth: 0, overflowWrap: 'anywhere', display: 'flex', flexDirection: 'column', gap: '10px',
            border: 1, borderColor: 'divider', borderRadius: '10px', p: '14px 16px', bgcolor: 'background.inspector',
          }}>
            <Box component="span" sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary' }}>KEY FACTS</Box>
            {card.facts.map((f) => (
              <Box key={f.key} sx={{ display: 'flex', flexDirection: 'column', gap: '1px', fontSize: 12 }}>
                <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{f.label}</Box>
                <span>{f.value}</span>
              </Box>
            ))}
            <Link component={RouterLink} to={`/lineage?uri=${encodeURIComponent(card.model_uri)}`} sx={{ ...LINK, fontSize: 12 }}>View lineage →</Link>
            {card.evaluation_report_id && (
              <Link component={RouterLink} to={`/evaluation/${encodeURIComponent(card.evaluation_report_id)}`} sx={{ ...LINK, fontSize: 12 }}>
                Full evaluation report →
              </Link>
            )}
          </Box>
        </Box>
      )}
    </Box>
  );
}
