// New model wizard (redesign screen "TaskWizard"): modality → task → dataset → a ranked starting architecture →
// head and size, then the graph opens in Model Studio. Modalities, tasks, datasets and templates come from the API.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, Dialog, LinearProgress, Stack, TextField, Typography } from '@mui/material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import ChoiceCard from '../../components/ui/ChoiceCard.jsx';
import Stepper from '../../components/ui/Stepper.jsx';
import { formatBytes, formatCount } from '../../utils/format';
import { errorText } from '../../utils/plannedAction';
import * as api from './api';
import Can from '../../components/ui/Can.jsx';

const STEPS = ['Modality', 'Task', 'Data', 'Start from', 'Head and size'];

// Footer estimate: "11.2 M params · ~1.4 GB" and the batch size it assumes.
const estimateParts = (s) => {
  if (!s || typeof s.parameters !== 'number') return null;
  const memory = s.training_bytes_estimate ?? s.training_bytes;
  return {
    main: [`${formatCount(s.parameters)} params`, memory ? `~${formatBytes(memory)}` : null].filter(Boolean).join(' · '),
    batch: s.batch_example,
  };
};

// A template's size note: "11.2 M · 1.4 GB"; '—' when the template has no size (a blank graph).
const noteText = (t) => {
  if (typeof t?.parameters !== 'number') return '—';
  const memory = t.training_bytes_estimate ?? t.training_bytes;
  return [formatCount(t.parameters), memory ? formatBytes(memory) : null].filter(Boolean).join(' · ');
};

const schemaText = (details) => (Array.isArray(details?.schema)
  ? details.schema.map((f) => `${f.name} ${f.dtype} [${(f.shape || []).join(', ')}]`).join(' · ')
  : null);

// The choices a link can open the wizard with (?modality=&task=&dataset=&template=&step=, step counted from 1), e.g.
// "New model" from a dataset. The step stops at the first choice still to make.
const fromSearch = (search) => {
  const choice = { modality: search.get('modality'), taskId: search.get('task'), datasetId: search.get('dataset'), templateId: search.get('template') };
  const made = [choice.modality, choice.taskId, choice.datasetId, choice.templateId].findIndex((v) => !v);
  const wanted = Math.max(0, (Number(search.get('step')) || 1) - 1);
  return { choice, step: Math.min(wanted, made < 0 ? 4 : made, 3) };
};

export default function TaskWizard() {
  const navigate = useNavigate();
  const [search] = useSearchParams();
  const [initial] = useState(() => fromSearch(search));
  const [step, setStep] = useState(initial.step);
  const [tasks, setTasks] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [templates, setTemplates] = useState(null);
  const [details, setDetails] = useState(null);
  const [choice, setChoice] = useState(initial.choice);
  const [head, setHead] = useState({ numClasses: '', name: '' });
  const [instance, setInstance] = useState(null);
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);


  useEffect(() => {
    let cancelled = false;
    api.listTasks().then((t) => { if (!cancelled) setTasks(Array.isArray(t) ? t : []); })
      .catch((e) => { if (!cancelled) { setTasks([]); setNotice(errorText(e)); } });
    api.listDatasets().then((d) => { if (!cancelled) setDatasets(Array.isArray(d) ? d : []); }).catch(() => {});
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!choice.datasetId) return undefined;
    let cancelled = false;
    api.getDatasetDetails(choice.datasetId).then((d) => { if (!cancelled) setDetails(d); }).catch(() => {});
    return () => { cancelled = true; };
  }, [choice.datasetId]);

  useEffect(() => {
    if (step !== 3) return undefined;
    let cancelled = false;
    api.listTemplates(choice.modality, choice.taskId, choice.datasetId)
      .then((t) => {
        if (cancelled) return;
        const list = Array.isArray(t) ? t : [];
        setTemplates(list);
        setChoice((c) => ({ ...c, templateId: c.templateId ?? list[0]?.id ?? null }));
      })
      .catch((e) => { if (!cancelled) { setTemplates([]); setNotice(errorText(e)); } });
    return () => { cancelled = true; };
  }, [step, choice.modality, choice.taskId, choice.datasetId]);

  const modality = tasks?.find((m) => m.modality === choice.modality) || null;
  const task = modality?.tasks.find((t) => t.id === choice.taskId) || null;
  const fitting = modality ? datasets.filter((d) => modality.dataset_kinds.includes(d.kind)) : [];
  const dataset = datasets.find((d) => d.id === choice.datasetId) || null;
  const template = templates?.find((t) => t.id === choice.templateId) || null;

  const body = () => ({
    dataset_id: choice.datasetId,
    task_id: choice.taskId,
    num_classes: head.numClasses === '' ? null : Number(head.numClasses),
    size: null,
    name: head.name.trim() || null,
  });

  const instantiate = async () => {
    const data = await api.instantiate(choice.templateId, body());
    setInstance(data);
    return data;
  };

  const canContinue = [choice.modality, choice.taskId, choice.datasetId, choice.templateId, true][step];

  const next = async () => {
    setNotice(null);
    if (step < 3) { setStep(step + 1); return; }
    setBusy(true);
    try {
      if (step === 3) {
        await instantiate();
        setStep(4);
        return;
      }
      const built = await instantiate();
      const saved = await api.saveGraph(built.package);
      navigate(`/studio/models/${encodeURIComponent(saved.id)}`);
    } catch (e) {
      setNotice(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const chosen = [
    modality && { k: '1 · Modality', v: modality.label, d: modality.item_label },
    task && { k: '2 · Task', v: task.label, d: details?.classes?.length ? `${details.classes.length} classes` : null },
    dataset && step > 2 && { k: '3 · Data', v: dataset.name, d: schemaText(details) || dataset.kind_label },
    template && step > 3 && { k: '4 · Start from', v: template.name },
  ].filter(Boolean);

  const estimate = estimateParts(instance?.summary) || estimateParts(template);
  // Items, not files: a table is one file, so its file count is only the item count for an image folder (ISS-0242).
  const itemCount = dataset?.item_count ?? (dataset?.kind === 'image_folder' ? dataset.files : null);
  const ranked = [choice.modality, choice.taskId].filter(Boolean).join(' · ')
    + (itemCount != null && modality?.item_label ? ` · ${itemCount.toLocaleString()} ${modality.item_label}` : '');

  return (
    <Box>
            <Dialog
        open
        onClose={() => navigate(-1)}
        maxWidth={false}
        sx={{ '& .MuiDialog-container': { alignItems: 'flex-start' } }}
        slotProps={{
          backdrop: { sx: { bgcolor: 'home.scrim' } },
          paper: {
            'aria-label': 'New model wizard',
            sx: { m: 0, mt: '70px', width: 722, maxWidth: '92%', borderRadius: '14px', border: 1, borderColor: 'line.frame', boxShadow: '0 30px 80px rgba(0,0,0,0.30)', overflow: 'hidden', lineHeight: 'normal' },
          },
        }}
      >
        <Box sx={{ p: '16px 22px 12px', borderBottom: 1, borderColor: 'divider', display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <Typography sx={{ fontSize: 15, fontWeight: 700, lineHeight: 'normal' }}>New model</Typography>
          <Stepper steps={STEPS} active={step} />
        </Box>
        {!tasks && <LinearProgress />}
        <Box sx={{ display: 'flex' }}>
          <Box sx={{ flex: '0 0 190px', boxSizing: 'content-box', bgcolor: 'background.inspector', borderRight: 1, borderColor: 'divider', p: '14px 16px', display: 'flex', flexDirection: 'column', gap: '10px', fontSize: 12 }}>
            <Typography sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary', lineHeight: 'normal' }}>Chosen so far</Typography>
            {chosen.length === 0 && <Typography variant="caption" sx={{ lineHeight: 'normal' }}>Nothing yet.</Typography>}
            {chosen.map((c) => (
              <Box key={c.k} sx={{ display: 'flex', flexDirection: 'column', gap: '1px' }}>
                <Typography variant="caption" component="div" sx={{ lineHeight: 'normal' }}>{c.k}</Typography>
                <Typography sx={{ fontSize: 12, fontWeight: 600, lineHeight: 'normal' }}>{c.v}</Typography>
                {c.d && <Typography variant="caption" component="div" sx={{ lineHeight: 'normal' }}>{c.d}</Typography>}
              </Box>
            ))}
          </Box>
          <Stack spacing={1} sx={{ flexGrow: 1, p: '14px 18px', minWidth: 0 }} role="radiogroup" aria-label={STEPS[step]}>
            {notice && <Alert severity="error" onClose={() => setNotice(null)}>{notice}</Alert>}
            {step === 0 && (tasks || []).map((m) => (
              <ChoiceCard key={m.modality} title={m.label} description={m.tasks.map((t) => t.label).join(' · ')}
                          selected={choice.modality === m.modality}
                          onSelect={() => setChoice({ modality: m.modality, taskId: null, datasetId: null, templateId: null })} />
            ))}
            {step === 1 && modality?.tasks.map((t) => (
              <ChoiceCard key={t.id} title={t.label} description={t.disabled ? t.disabled_reason : null} disabled={t.disabled}
                          selected={choice.taskId === t.id} onSelect={() => setChoice({ ...choice, taskId: t.id, templateId: null })} />
            ))}
            {step === 2 && (fitting.length ? fitting.map((d) => (
              <ChoiceCard key={d.id} title={d.name} description={d.kind_label} note={`${d.files.toLocaleString()} files`}
                          selected={choice.datasetId === d.id} onSelect={() => setChoice({ ...choice, datasetId: d.id, templateId: null })} />
            )) : (
              <Typography variant="body2" color="text.secondary">
                No dataset of a fitting kind in this project. Upload one on the Datasets page first.
              </Typography>
            ))}
            {step === 3 && (
              <>
                <Box sx={{ display: 'flex', flexDirection: 'column' }}>
                  <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>Start from</Typography>
                  <Typography variant="caption" sx={{ lineHeight: 'normal' }}>{`Ranked for ${ranked}`}</Typography>
                </Box>
                {!templates && <LinearProgress />}
                {(templates || []).map((t, i) => (
                  <ChoiceCard key={t.id} title={t.name} tag={t.rank_label} tagColor={i === 0 ? 'success' : 'default'}
                              description={t.description || t.task} note={noteText(t)}
                              selected={choice.templateId === t.id} onSelect={() => setChoice({ ...choice, templateId: t.id })} />
                ))}
              </>
            )}
            {step === 4 && (
              <Stack spacing={1.5} sx={{ maxWidth: 360 }}>
                <TextField size="small" type="number" label="Output classes" value={head.numClasses}
                           helperText="Empty: taken from the dataset"
                           onChange={(e) => setHead({ ...head, numClasses: e.target.value })} slotProps={{ htmlInput: { min: 1 } }} />
                <TextField size="small" label="Graph name" value={head.name} placeholder={instance?.package?.name || ''}
                           onChange={(e) => setHead({ ...head, name: e.target.value })} />
                {!!instance?.diagnostics?.length && instance.diagnostics.map((d) => (
                  <Alert key={d.message || JSON.stringify(d)} severity={d.severity === 'error' ? 'error' : 'warning'}>{d.message}</Alert>
                ))}
              </Stack>
            )}
          </Stack>
        </Box>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', p: '12px 18px', borderTop: 1, borderColor: 'divider', bgcolor: 'background.inspector' }}>
          {estimate && (
            <Typography sx={{ fontSize: 12, lineHeight: 'normal' }}>
              <Box component="span" sx={{ display: 'inline-block', width: 7, height: 7, borderRadius: '50%', bgcolor: 'primary.main', mr: '5px', verticalAlign: '1px' }} />
              {'Estimate: '}<b>{estimate.main}</b>{estimate.batch ? ` at batch ${estimate.batch}` : ''}
            </Typography>
          )}
          <Box sx={{ flexGrow: 1 }} />
          <Button variant="outlined" onClick={() => navigate(-1)}>Cancel</Button>
          <Button variant="outlined" onClick={() => { setNotice(null); setStep(step - 1); }} disabled={step === 0 || busy}>Back</Button>
          <Can action={step === 4 ? 'write' : 'read'} what="create a model"><Button variant="contained" onClick={next} disabled={!canContinue || busy}>{step === 4 ? 'Open in Model Studio' : 'Continue'}</Button></Can>
        </Box>
      </Dialog>
    </Box>
  );
}
