// One data generator (D25 §9.5): its settings, seed, output and verifier chain on the left; Preview (a few rows of the
// document as edited, nothing written), Runs and Report on the right. Generate runs the saved revision.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, IconButton, LinearProgress, MenuItem, TextField, Tooltip, Typography } from '@mui/material';
import { Casino } from '@mui/icons-material';
import { Link as RouterLink, useParams } from 'react-router-dom';
import { Callout, PageHeading, SegmentedControl, flowingBleedSx } from '../../components/ui';
import SchemaFields from '../../components/ui/SchemaFields.jsx';
import Can from '../../components/ui/Can.jsx';
import { fieldLabelSx } from '../../components/ui/compactStyles';
import { errorText } from '../../utils/plannedAction';
import useUnsavedGuard from '../../hooks/useUnsavedGuard';
import { listSteps } from '../DataPipelines/api';
import PreviewPane from '../DataPipelines/PreviewPane.jsx';
import * as api from './api';
import { MODALITY_LABELS, fieldError, exclusionText, funnelText, generationText, isDirty, resourceOptions } from './generatorDocument';
import VerifierChain from './VerifierChain.jsx';
import GenerateDialog from './GenerateDialog.jsx';
import RunsTab from './RunsTab.jsx';
import ReportTab from './ReportTab.jsx';

const TABS = [{ id: 'preview', label: 'Preview' }, { id: 'runs', label: 'Runs' }, { id: 'report', label: 'Report' }];
const MAX_SEED = 2 ** 31 - 1;

function Section({ title, children }) {
  return (
    <Box component="section" aria-label={title} sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Box component="span" sx={fieldLabelSx}>{title}</Box>
      {children}
    </Box>
  );
}

// The kind output (GET /data-generators/kinds) each folder format needs; null: none can write it.
const FOLDER_FORMATS = { image_folder: 'image_folder', image_text: null, audio_folder: 'audio_folder', audio_text: 'audio_folder' };

export default function DataGeneratorEditor() {
  const { id } = useParams();
  const [kinds, setKinds] = useState([]);
  const [verifiers, setVerifiers] = useState([]);
  const [formats, setFormats] = useState([]);
  const [saved, setSaved] = useState(null);
  const [edited, setEdited] = useState(null);
  const [tab, setTab] = useState('preview');
  const [advanced, setAdvanced] = useState(false);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);
  const [problem, setProblem] = useState(null); // { field, message } of the last 400
  const [generating, setGenerating] = useState(false);
  const [runsVersion, setRunsVersion] = useState(0);
  const [reportRun, setReportRun] = useState(null);
  const [datasets, setDatasets] = useState([]);

  useEffect(() => {
    let cancelled = false;
    const fail = (e) => !cancelled && setNotice({ severity: 'error', text: errorText(e) });
    api.getGenerator(id).then((g) => { if (!cancelled) { setSaved(g); setEdited(g); } }).catch(fail);
    api.listKinds().then((k) => !cancelled && setKinds(k || [])).catch(fail);
    api.listVerifiers().then((v) => !cancelled && setVerifiers(v || [])).catch(fail);
    // Verifier fields may name a project dataset (decontamination's evaluation set).
    api.listDatasets().then((d) => !cancelled && setDatasets(Array.isArray(d) ? d : [])).catch(() => {});
    // The formats a dataset can be written in come from the Write dataset step of the data-pipeline catalog.
    listSteps().then((steps) => {
      const field = (steps || []).find((s) => s.id === 'write_dataset')?.fields?.find((f) => f.key === 'format');
      if (!cancelled) setFormats(field?.options || []);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [id]);

  const doc = edited?.document;
  const kind = kinds.find((k) => k.id === doc?.kind);
  const dirty = isDirty(saved, edited);
  useUnsavedGuard(dirty);
  const setDoc = (patch) => setEdited((cur) => ({ ...cur, document: { ...cur.document, ...patch } }));
  const setOutput = (patch) => setDoc({ output: { ...doc.output, ...patch } });

  const report = (e) => {
    const field = fieldError(e);
    setProblem(field);
    setNotice({ severity: 'error', text: field ? field.message : errorText(e) });
  };
  const save = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const next = await api.saveGenerator(edited);
      setSaved(next);
      setEdited(next);
      setProblem(null);
      setNotice({ severity: 'success', text: `Saved as revision r${next.revision}.` });
    } catch (e) {
      if (e?.httpStatus === 409) setNotice({ severity: 'error', text: 'Changed elsewhere since you opened it. Reload to see the latest revision; your edits are kept until then.', reload: true });
      else report(e);
    } finally {
      setBusy(false);
    }
  };
  // Spot checks save a new revision (the exclusion list); keep unsaved edits and take the new revision and list.
  const applyExclusions = (next) => {
    setSaved(next);
    setEdited((e) => (dirty ? { ...e, revision: next.revision, document: { ...e.document, exclusions: next.document.exclusions } } : next));
  };
  const clearExclusions = async () => {
    setBusy(true);
    try {
      applyExclusions(await api.updateExclusions(id, [], saved.revision, true));
      setNotice({ severity: 'success', text: 'Cleared the excluded rows; saved as a new revision.' });
    } catch (e) {
      report(e);
    } finally {
      setBusy(false);
    }
  };
  const reload = async () => {
    const g = await api.getGenerator(id);
    setSaved(g);
    setEdited(g);
    setNotice(null);
  };
  const runPreview = async () => {
    setBusy(true);
    setNotice(null);
    setTab('preview');
    try {
      setPreview(await api.previewGenerator(id, edited.document, kind?.limits?.preview_rows || 20));
      setProblem(null);
    } catch (e) {
      report(e);
    } finally {
      setBusy(false);
    }
  };

  const excludedCount = (saved?.document?.exclusions || []).length;
  // A folder format (image or audio) shows only for kinds that write those files; tables suit every kind. Image-text
  // pairs need captions, which a Caption images step adds in a data pipeline: a generator cannot write them.
  const formatOptions = formats.filter((o) => (o.value in FOLDER_FORMATS ? kind?.output === FOLDER_FORMATS[o.value] : true));
  const errorIndex = problem?.field?.startsWith('verifiers.') ? Number(problem.field.split('.')[1]) : null;
  const subtitle = doc ? [MODALITY_LABELS[doc.modality] || doc.modality, kind?.name || doc.kind, `r${saved.revision}`].join(' · ') : undefined;
  const settingsFields = [...(kind?.fields || []), ...(advanced ? kind?.advanced_fields || [] : [])];

  return (
    <Box sx={{ ...flowingBleedSx, flexDirection: 'column' }}>
      <PageHeading title={edited?.name || 'Data generator'} subtitle={subtitle} tag={dirty ? 'Unsaved' : undefined}>
        {dirty && <Can action="write" what="save a data generator"><Button variant="outlined" onClick={save} disabled={busy}>Save</Button></Can>}
        <Can action="write" what="preview a data generator"><Button variant="outlined" onClick={runPreview} disabled={busy || !kind}>Preview</Button></Can>
        <Can action="write" what="run a data generator">
          <Tooltip title={dirty ? 'Save first: a run uses a saved revision' : ''}>
            <span><Button variant="contained" onClick={() => setGenerating(true)} disabled={busy || dirty || !saved}>Generate…</Button></span>
          </Tooltip>
        </Can>
      </PageHeading>
      {!edited && !notice && <LinearProgress />}
      {busy && <LinearProgress />}
      {notice && (
        <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ borderRadius: 0 }}
          action={notice.reload ? <Button color="inherit" size="small" onClick={reload}>Reload</Button> : undefined}>
          {notice.text}
        </Alert>
      )}
      {edited && doc && (
        <Box sx={{ flexGrow: 1, display: 'flex', flexDirection: { xs: 'column', md: 'row' }, minHeight: 0 }}>
          <Box component="aside" aria-label="Generator settings" sx={{ width: { xs: 'auto', md: 'min(360px, 45%)', lg: 360 }, flexShrink: 0, overflowY: 'auto', borderRight: 1, borderRightWidth: { xs: 0, md: 1 }, borderBottom: 1, borderBottomWidth: { xs: 1, md: 0 }, borderColor: 'divider', p: 2, display: 'flex', flexDirection: 'column', gap: 2.5 }}>
            <TextField size="small" label="Name" value={edited.name} onChange={(e) => setEdited({ ...edited, name: e.target.value })}
              slotProps={{ htmlInput: { maxLength: 120 } }} />
            <Section title="Settings">
              {kind?.description && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{kind.description}</Typography>}
              {kind?.warning && <Callout tone="warning">{kind.warning}</Callout>}
              {kind?.calls_model && (
                <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
                  {'Keys are project secrets: add one on the '}<RouterLink to="/secrets">Secrets</RouterLink>
                  {' screen, allow it for the Data pipeline stage, and write secret://NAME. Previews make a few paid requests; answers are cached.'}
                </Typography>
              )}
              {problem?.field?.startsWith('settings') && <Callout tone="warning">{problem.message}</Callout>}
              <SchemaFields fields={settingsFields} values={doc.settings} onChange={(settings) => setDoc({ settings })} disabled={busy}
                optionsFor={(field) => resourceOptions(field, datasets)} />
              {kind?.advanced_fields?.length > 0 && (
                <Box><Button size="small" onClick={() => setAdvanced(!advanced)}>{advanced ? 'Hide advanced' : 'Advanced…'}</Button></Box>
              )}
              <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
                <TextField size="small" type="number" label="Seed" value={doc.seed} sx={{ flexGrow: 1 }}
                  onChange={(e) => setDoc({ seed: e.target.value === '' ? 0 : Number(e.target.value) })}
                  helperText="The same settings and seed give the same rows" slotProps={{ htmlInput: { min: 0, max: MAX_SEED } }} />
                <IconButton aria-label="New random seed" onClick={() => setDoc({ seed: Math.floor(Math.random() * MAX_SEED) })}><Casino fontSize="small" /></IconButton>
              </Box>
            </Section>
            <Section title="Output">
              {problem?.field?.startsWith('output') && <Callout tone="warning">{problem.message}</Callout>}
              <TextField size="small" label="Dataset name" value={doc.output.dataset_name} placeholder={edited.name}
                onChange={(e) => setOutput({ dataset_name: e.target.value })} helperText="Empty: the generator's name" />
              <TextField select size="small" label="Format" value={formatOptions.some((o) => o.value === doc.output.format) ? doc.output.format : ''}
                onChange={(e) => setOutput({ format: e.target.value })}>
                {formatOptions.map((o) => <MenuItem key={o.value} value={o.value} disabled={o.disabled}>{o.label}{o.note ? ` (${o.note})` : ''}</MenuItem>)}
              </TextField>
              <TextField size="small" type="number" label="Rows per run" value={doc.output.default_rows}
                onChange={(e) => setOutput({ default_rows: e.target.value === '' ? 1 : Number(e.target.value) })}
                slotProps={{ htmlInput: { min: 1, max: kind?.limits?.max_rows } }} />
              <TextField size="small" label="Mark column" value={doc.output.mark_column} onChange={(e) => setOutput({ mark_column: e.target.value })}
                helperText="Optional: a 0/1 column that marks synthetic rows (it becomes a feature unless you drop it)" />
            </Section>
            {excludedCount > 0 && (
              <Section title="Excluded rows">
                <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>
                  {`${exclusionText(excludedCount)} (marked bad in spot checks). Runs drop them.`}
                </Typography>
                <Box>
                  <Can action="write" what="clear the excluded rows">
                    <Button size="small" color="warning" onClick={clearExclusions} disabled={busy}>Clear</Button>
                  </Can>
                </Box>
              </Section>
            )}
            <VerifierChain chain={doc.verifiers} verifiers={verifiers} modality={doc.modality} disabled={busy} errorIndex={errorIndex}
              optionsFor={(field) => resourceOptions(field, datasets)}
              onChange={(chain) => setDoc({ verifiers: chain })} />
            <Section title="Used by">
              {saved.used_by.length === 0
                ? <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>No data pipeline uses it. Add a Generator source step to one to use it there.</Typography>
                : saved.used_by.map((u) => (
                  <RouterLink key={u.id} to={`/data-pipelines/${encodeURIComponent(u.id)}`}>
                    {`${u.name} (${u.revision ? `pins r${u.revision}` : 'follows the latest'})`}
                  </RouterLink>
                ))}
            </Section>
          </Box>
          <Box sx={{ flexGrow: 1, minWidth: 0, display: 'flex', flexDirection: 'column', overflow: 'auto', p: 2, gap: 1.5 }}>
            <Box><SegmentedControl variant="pill" ariaLabel="View" value={tab} options={TABS} onChange={setTab} /></Box>
            {tab === 'preview' && (!preview ? (
              <Typography sx={{ fontSize: 13, color: 'text.secondary' }}>
                Preview generates and verifies a few rows of the settings as they are now (saved or not); nothing is written.
              </Typography>
            ) : (
              <>
                {preview.funnel && <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{funnelText(preview.funnel)}</Typography>}
                {preview.generation && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{generationText(preview.generation)}</Typography>}
                <PreviewPane pipelineId={id} preview={preview} fileUrl={api.previewFileUrl} title="Generated rows" sx={{ maxHeight: 'none', borderTop: 0, p: 0 }}
                  problems={(preview.diagnostics || []).map((d) => ({ ...d, title: null }))} />
              </>
            ))}
            {tab === 'runs' && <RunsTab generatorId={id} refresh={runsVersion} onReport={(executionId) => { setReportRun(executionId); setTab('report'); }} />}
            {tab === 'report' && <ReportTab generatorId={id} executionId={reportRun} revision={saved?.revision} labelColumn={doc?.settings?.label_column || doc?.verifiers?.find((v) => v.settings?.label_column)?.settings.label_column || ''} onExcluded={applyExclusions} />}
          </Box>
        </Box>
      )}
      {generating && saved && (
        <GenerateDialog generator={saved} limits={kind?.limits} callsModel={Boolean(kind?.calls_model)} onClose={() => setGenerating(false)}
          onStarted={() => { setGenerating(false); setRunsVersion((v) => v + 1); setTab('runs'); setNotice({ severity: 'success', text: 'Generating. Follow it in Runs.' }); }} />
      )}
    </Box>
  );
}
