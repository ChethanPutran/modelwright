// Create a project (redesign "New Project": name, description, a starting point and initial members), or rename one /
// change its description (ISS-0057). The starting points are the backend's (GET /projects/templates); a "copy" entry
// asks for the project to copy from; people come from GET /projects/candidates.
import { useEffect, useState } from 'react';
import {
  Alert, Autocomplete, Box, Button, ButtonBase, Checkbox, Dialog, DialogActions, DialogContent, FormControlLabel,
  MenuItem, Stack, TextField, Tooltip, Typography,
} from '@mui/material';
import { apiService } from '../services/api';
import { DEFAULT_PROJECT } from '../services/project.js';
import FormRow from './ui/FormRow.jsx';
import Can from '../components/ui/Can.jsx';

const errorText = (err) => err?.detail || err?.message || String(err);

// A template of the Templates gallery as a starting point (its id cannot clash with a GET /projects/templates one).
const galleryTile = (t) => ({
  id: `gallery:${t.id}`, label: t.name, subtitle: t.summary, disabled: t.disabled, disabled_reason: t.disabled_reason,
  gallery: true, pipeline_template_id: t.id,
});

function StartTile({ template, selected, onSelect, sheet }) {
  // sheet: the New Project design's tile (control-grey border, a pale-blue selected fill, normal line height).
  const tile = (
    <ButtonBase
      role="radio"
      aria-checked={selected}
      disabled={template.disabled}
      onClick={onSelect}
      sx={{
        width: '100%', height: '100%', display: 'flex', flexDirection: 'column', alignItems: 'flex-start',
        justifyContent: 'flex-start', gap: sheet ? '4px' : 0.5,
        textAlign: 'left', p: sheet ? '10px' : 1.25, borderRadius: '8px', border: selected ? 2 : 1,
        borderColor: selected ? 'primary.main' : sheet ? 'line.control' : 'divider',
        bgcolor: selected ? (sheet ? 'home.selectedTint' : 'action.selected') : 'background.paper',
        opacity: template.disabled ? 0.55 : 1,
      }}
    >
      <Typography sx={{ fontSize: 12, fontWeight: 600, ...(sheet && { lineHeight: 'normal' }) }}>{template.label}</Typography>
      <Typography variant="caption" sx={{
        display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden',
        ...(sheet && { lineHeight: 'normal', color: selected ? 'home.textStrong' : 'text.secondary' }),
      }}
      >
        {template.subtitle || template.description}
      </Typography>
    </ButtonBase>
  );
  return template.disabled && template.disabled_reason
    ? <Tooltip title={template.disabled_reason}><span>{tile}</span></Tooltip>
    : tile;
}

/**
 * `project` given: edit it. Otherwise create one, starting from `initialTemplateId` when given, or from
 * `pipelineTemplateId` (a template of the Templates gallery), which is then chosen, and listed
 * first unless a starting point already creates it.
 * `onDone(project, template)` gets the saved project and, on create, the chosen starting point.
 * Mount it only while open (or give it a `key`), so the fields start from `project` each time.
 * `variant="sheet"` draws it as the New Project design's sheet: hung from the top of the window, no dimmed backdrop,
 * 28 px fields with a focus ring and a native checkbox.
 */
const SHEET_FIELD = {
  '& .MuiOutlinedInput-root': {
    fontSize: 13, borderRadius: '6px', lineHeight: 'normal',
    '& fieldset': { borderColor: 'line.frame' },
    '&.Mui-focused': { boxShadow: '0 0 0 3px rgba(0,122,255,0.35)' },
    '&.Mui-focused fieldset': { borderColor: 'line.frame', borderWidth: 1 },
  },
};

export default function ProjectDialog({ open, project = null, initialTemplateId = null, pipelineTemplateId = null, onClose, onDone, variant = 'dialog' }) {
  const sheet = variant === 'sheet';
  const creating = !project;
  const [name, setName] = useState(project?.name || '');
  const [description, setDescription] = useState(project?.description || '');
  const [templates, setTemplates] = useState([]);
  const [templateId, setTemplateId] = useState(initialTemplateId);
  const [projects, setProjects] = useState([]);
  const [copyFrom, setCopyFrom] = useState('');
  const [onlyMe, setOnlyMe] = useState(true);
  const [candidates, setCandidates] = useState({ items: [] });
  const [members, setMembers] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!creating) return undefined;
    let cancelled = false;
    const gallery = pipelineTemplateId
      ? apiService.request(`/pipelines/templates/${encodeURIComponent(pipelineTemplateId)}`).then((t) => [galleryTile(t)])
      : Promise.resolve([]);
    Promise.all([gallery, apiService.listProjectTemplates()])
      .then(([picked, starts]) => {
        if (cancelled) return;
        // A starting point that creates the same pipeline is chosen instead of listing the template twice.
        const same = (starts || []).find((t) => pipelineTemplateId && t.pipeline_template_id === pipelineTemplateId);
        const list = same ? starts : [...picked, ...(starts || [])];
        setTemplates(list);
        if (picked.length) {
          setTemplateId((same || picked[0]).id);
          return;
        }
        setTemplateId((cur) => cur ?? list.find((t) => !t.disabled)?.id ?? null);
      })
      .catch((err) => !cancelled && setError(errorText(err)));
    apiService.listProjects().then((list) => !cancelled && setProjects(list || [])).catch(() => {});
    return () => { cancelled = true; };
  }, [creating, pipelineTemplateId]);

  useEffect(() => {
    if (!creating || onlyMe) return undefined;
    let cancelled = false;
    apiService.request('/projects/candidates')
      .then((list) => !cancelled && setCandidates({ items: Array.isArray(list) ? list : [] }))
      .catch((err) => !cancelled && setError(errorText(err)));
    return () => { cancelled = true; };
  }, [creating, onlyMe]);

  const template = templates.find((t) => t.id === templateId) || null;
  const copying = template?.kind === 'copy';
  // The starting point asked for is not loaded (yet): creating now would make an empty project instead.
  const missingTemplate = Boolean(initialTemplateId || pipelineTemplateId) && !template;

  const save = async (event) => {
    event.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const body = { name: name.trim(), description: description.trim() || null };
      if (creating) {
        if (template?.gallery) body.pipeline_template_id = template.pipeline_template_id;
        else if (template && !copying) body.template_id = template.id;
        if (copying && copyFrom) body.copy_from_project_id = copyFrom;
        if (!onlyMe && members.length) body.member_ids = members.map((m) => m.id);
      }
      const saved = creating ? await apiService.createProject(body) : await apiService.updateProject(project.id, body);
      onDone(saved, creating ? template : null);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={busy ? undefined : onClose}
      fullWidth={!sheet}
      maxWidth={sheet ? false : 'sm'}
      slotProps={sheet ? {
        backdrop: { invisible: true },
        paper: {
          sx: {
            m: 0, position: 'absolute', top: 52, width: 678, maxHeight: 'calc(100% - 68px)', maxWidth: 'calc(100vw - 32px)', borderRadius: '0 0 12px 12px',
            border: 1, borderTop: 0, borderColor: 'line.control', boxShadow: '0 18px 40px rgba(0,0,0,0.2)',
          },
        },
      } : undefined}
      sx={sheet ? { '& .MuiDialog-container': { alignItems: 'flex-start' } } : undefined}
    >
      <form onSubmit={save}>
        <DialogContent sx={sheet
          ? { p: '24px 28px 18px', display: 'flex', flexDirection: 'column', gap: '18px', lineHeight: 'normal' }
          : { px: 3.5, pt: 3, display: 'flex', flexDirection: 'column', gap: 2.25 }}
        >
          <Box sx={sheet ? { display: 'flex', flexDirection: 'column', gap: '4px' } : undefined}>
            <Typography component="h2" sx={{ fontSize: 17, fontWeight: 700, ...(sheet && { lineHeight: 'normal' }) }}>{creating ? 'New Project' : 'Edit project'}</Typography>
            {creating && (
              <Typography
                sx={[{
                  color: "text.secondary"
                }, sheet ? { fontSize: 13, lineHeight: 1.45 } : { fontSize: 13, mt: 0.5 }]}>
                Everything you build, run and produce in a project stays in it.
              </Typography>
            )}
          </Box>
          {error && <Alert severity="error">{error}</Alert>}
          <Box sx={{ display: 'grid', gridTemplateColumns: '110px minmax(0, 1fr)', gap: '12px 14px', alignItems: 'center' }}>
            <FormRow label="Name:" htmlFor="np-name">
              <TextField id="np-name" autoFocus required fullWidth size="small" value={name}
                         onChange={(e) => setName(e.target.value)}
                         slotProps={{ htmlInput: { maxLength: 255, ...(sheet && { style: { height: 30, padding: '0 9px', boxSizing: 'border-box' } }) } }}
                         sx={sheet ? SHEET_FIELD : undefined} />
            </FormRow>
            <FormRow label="Description:" htmlFor="np-desc" top>
              <TextField id="np-desc" fullWidth size="small" multiline minRows={3} value={description}
                         placeholder="What this project is for (optional)"
                         onChange={(e) => setDescription(e.target.value)} slotProps={{ htmlInput: { maxLength: 2000 } }}
                         sx={sheet ? { ...SHEET_FIELD, '& .MuiOutlinedInput-root': { ...SHEET_FIELD['& .MuiOutlinedInput-root'], p: '7px 9px' }, '& textarea': { lineHeight: 'normal' } } : undefined} />
            </FormRow>
            {creating && (
              <FormRow label="Start from:" top>
                <Box role="radiogroup" aria-label="Start from" sx={{ display: 'grid', gap: 1, gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'repeat(3, minmax(0, 1fr))' } }}>
                  {templates.map((t) => (
                    <StartTile key={t.id} template={t} sheet={sheet} selected={t.id === templateId} onSelect={() => setTemplateId(t.id)} />
                  ))}
                </Box>
                {copying && (
                  <TextField select size="small" fullWidth label="Project to copy" value={copyFrom} sx={{ mt: 1.5 }}
                             onChange={(e) => setCopyFrom(e.target.value)}>
                    {projects.filter((p) => p.id !== DEFAULT_PROJECT).map((p) => <MenuItem key={p.id} value={p.id}>{p.name}</MenuItem>)}
                  </TextField>
                )}
              </FormRow>
            )}
            {creating && (
              <FormRow label="Members:" top={!sheet}>
                <Stack spacing={1}>
                  {sheet ? (
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: 13 }}>
                      <Box component="input" id="np-private" type="checkbox" checked={onlyMe} onChange={(e) => setOnlyMe(e.target.checked)}
                        sx={{ m: '3px 3px 3px 4px', accentColor: (t) => t.palette.primary.main }} />
                      <label htmlFor="np-private">Only me for now (add people later in Access)</label>
                    </Box>
                  ) : (
                    <FormControlLabel
                      control={<Checkbox size="small" checked={onlyMe} onChange={(e) => setOnlyMe(e.target.checked)} />}
                      label={<Typography sx={{ fontSize: 13 }}>Only me for now (add people later in Access)</Typography>}
                    />
                  )}
                  {!onlyMe && (
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                      <Autocomplete
                        multiple
                        size="small"
                        fullWidth
                        options={candidates.items}
                        value={members}
                        onChange={(_, v) => setMembers(v)}
                        getOptionLabel={(c) => `${c.name} <${c.email}>`}
                        isOptionEqualToValue={(a, b) => a.id === b.id}
                        renderInput={(params) => <TextField {...params} placeholder="Add people" />}
                      />
                    </Box>
                  )}
                </Stack>
              </FormRow>
            )}
          </Box>
        </DialogContent>
        <DialogActions sx={sheet ? { p: '6px 28px 24px', gap: '10px', '& > :not(style) ~ :not(style)': { ml: 0 } } : { px: 3.5, pb: 2.5 }}>
          <Button variant="outlined" onClick={onClose} disabled={busy} sx={sheet ? { px: '16px', borderColor: 'line.frame' } : undefined}>Cancel</Button>
          <Can action="write" platform what="create a project"><Button type="submit" variant="contained" disabled={busy || !name.trim() || (copying && !copyFrom) || missingTemplate || Boolean(template?.disabled)} sx={sheet ? { px: '16px' } : undefined}>
            {creating ? 'Create Project' : 'Save'}
          </Button></Can>
        </DialogActions>
      </form>
    </Dialog>
  );
}
