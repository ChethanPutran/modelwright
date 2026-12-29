// Settings as the design's preferences window: a side list of the catalog's sections (with a search over every setting)
// next to a form of titled groups of right-aligned "Label:" rows. Everything comes from GET /settings/catalog: the
// sections, groups and which fields apply (`visible_when`, followed as you edit). The section is in the URL
// (?section=storage), the search too (?q=redis). Settings the catalog marks `advanced` fold under a toggle in their
// group; saved values that wait for an API restart are listed above the form and marked on their tabs.
// Values are set in backend/.env and each control names the variable that sets it. Fields the catalog marks `editable`
// (with their min/max/step) can be changed here: Save sends PATCH /settings/runtime and shows its 422 errors by field.
import { useCallback, useEffect, useState } from 'react';
import { Alert, Box, Button, IconButton, LinearProgress, Paper, Tooltip, Typography } from '@mui/material';
import { Refresh } from '@mui/icons-material';
import { useSearchParams } from 'react-router-dom';
import { apiService } from '../../services/api';
import { DesignIcon, PageHeading, ToolbarActions, designPageSx } from '../../components/ui';
import { MONO_STACK } from '../../components/Theme';
import {
  changedValues, fieldErrors, isVisible, searchSettings, sectionsWithChanges, splitAdvanced, visibilityNote,
  waitingForRestart,
} from './settingsForm';
import BackupPanel from './BackupPanel';
import Can from '../../components/ui/Can.jsx';

// Pictures for the icon keys the catalog names.
const SECTION_ICONS = {
  general: 'settingsGeneral', execution: 'settingsCompute', machines: 'graphNodes', costs: 'settingsCosts',
  storage: 'settingsStorage', data: 'sources', security: 'settingsAccess', deployment: 'settingsDeploy',
};

const errText = (err) => (typeof err?.detail === 'string' ? err.detail : err?.message || 'Request failed');
const textValue = (field) => (field.type === 'list' ? (field.value || []).join(', ') : String(field.value ?? ''));

// The design's text box: 24 px high, 6 px padding, a 1 px frame line.
const boxSx = {
  height: 24, px: '6px', border: 1, borderColor: 'line.frame', borderRadius: '5px', font: 'inherit', fontSize: 13,
  color: 'text.primary', bgcolor: 'background.paper', boxSizing: 'content-box', outline: 'none',
};
const hintSx = { fontSize: 12, color: 'text.secondary' };
const lineSx = { display: 'flex', gap: '8px', alignItems: 'center' };

// How an editable setting takes effect, from the catalog.
const applyNote = (field) => [
  field.requires_restart ? 'Takes effect after a restart.' : 'Applies when saved.',
  field.overridden ? 'Saved here; overrides backend/.env.' : '',
  field.pending !== null && field.pending !== undefined ? `Saved: ${optionLabel(field, field.pending)}; restart the API to apply it.` : '',
].filter(Boolean).join(' ');

const optionLabel = (field, value) => (field.options || []).find((o) => o.value === value)?.label || String(value);

function EditableNumber({ field, draft, error, onDraft }) {
  const range = [field.min, field.max].every((v) => v !== null && v !== undefined) ? `${field.min}–${field.max}` : '';
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <Box sx={lineSx}>
        <Box
          component="input" type="number" id={`s-${field.key}`} value={draft ?? textValue(field)}
          min={field.min ?? undefined} max={field.max ?? undefined} step={field.step ?? 'any'}
          onChange={(e) => onDraft(field.key, e.target.value)} aria-invalid={Boolean(error)}
          title={`${field.key}${range ? ` (${range})` : ''}`}
          sx={{ ...boxSx, width: 72, borderColor: error ? 'error.main' : 'line.frame' }}
        />
        {range && <Box component="span" sx={hintSx}>{range}</Box>}
      </Box>
      {error && <Box component="span" role="alert" sx={{ ...hintSx, color: 'error.main' }}>{error}</Box>}
      <Box component="span" sx={hintSx}>{[field.help, applyNote(field)].filter(Boolean).join(' ')}</Box>
    </Box>
  );
}

// An editable choice or on/off setting (radio buttons or a checkbox) with how and when it applies.
function EditableChoice({ field, draft, error, onDraft }) {
  const chosen = draft ?? field.pending ?? field.value;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
      {field.type === 'boolean' ? (
        <Box component="label" sx={lineSx}>
          <input type="checkbox" checked={Boolean(draft ?? field.value)} onChange={(e) => onDraft(field.key, e.target.checked)} />
          {field.help || 'On'}
        </Box>
      ) : field.options.map((o) => (
        <Box component="label" key={o.value} sx={lineSx}>
          <input type="radio" name={field.key} checked={chosen === o.value} onChange={() => onDraft(field.key, o.value)} />
          {o.label}{o.value === field.value && field.pending ? ' (running now)' : ''}
        </Box>
      ))}
      {error && <Box component="span" role="alert" sx={{ ...hintSx, color: 'error.main' }}>{error}</Box>}
      <Box component="span" sx={hintSx}>{[field.type === 'boolean' ? '' : field.help, applyNote(field)].filter(Boolean).join(' ')}</Box>
    </Box>
  );
}

// An editable list (one URL per line).
function EditableList({ field, draft, error, onDraft }) {
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <Box
        component="textarea" id={`s-${field.key}`} rows={3} value={draft ?? (field.value || []).join('\n')}
        onChange={(e) => onDraft(field.key, e.target.value)} aria-invalid={Boolean(error)} title={field.key}
        placeholder="http://host:port/v1"
        sx={{ ...boxSx, width: 320, maxWidth: 'calc(100% - 14px)', fontFamily: MONO_STACK, fontSize: 12, borderColor: error ? 'error.main' : 'line.frame' }}
      />
      {error && <Box component="span" role="alert" sx={{ ...hintSx, color: 'error.main' }}>{error}</Box>}
      <Box component="span" sx={hintSx}>{[field.help, 'One per line.', applyNote(field)].filter(Boolean).join(' ')}</Box>
    </Box>
  );
}

function EditableText({ field, draft, error, onDraft }) {
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
      <Box
        component="input" id={`s-${field.key}`} value={draft ?? textValue(field)} placeholder="Not set" title={field.key}
        onChange={(e) => onDraft(field.key, e.target.value)} aria-invalid={Boolean(error)}
        sx={{ ...boxSx, width: 320, maxWidth: 'calc(100% - 14px)', borderColor: error ? 'error.main' : 'line.frame' }}
      />
      {error && <Box component="span" role="alert" sx={{ ...hintSx, color: 'error.main' }}>{error}</Box>}
      <Box component="span" sx={hintSx}>{[field.help, applyNote(field)].filter(Boolean).join(' ')}</Box>
    </Box>
  );
}

function Control({ field, draft, error, onDraft }) {
  if (field.editable && field.type === 'text') {
    return <EditableText field={field} draft={draft} error={error} onDraft={onDraft} />;
  }
  if (field.editable && field.type === 'list') {
    return <EditableList field={field} draft={draft} error={error} onDraft={onDraft} />;
  }
  if (field.editable && field.type === 'number') {
    return <EditableNumber field={field} draft={draft} error={error} onDraft={onDraft} />;
  }
  if (field.editable && (field.type === 'choice' || field.type === 'boolean')) {
    return <EditableChoice field={field} draft={draft} error={error} onDraft={onDraft} />;
  }
  const title = `Set by ${field.key} in backend/.env`;
  if (field.type === 'choice') {
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        {field.options.map((o) => (
          <Box component="label" key={o.value} sx={lineSx} title={title}>
            <input type="radio" name={field.key} checked={field.value === o.value} readOnly />{o.label}
          </Box>
        ))}
        {field.help && <Box component="span" sx={hintSx}>{field.help}</Box>}
      </Box>
    );
  }
  if (field.type === 'boolean') {
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <Box component="label" sx={lineSx} title={title}>
          <input type="checkbox" checked={Boolean(field.value)} readOnly />{field.help || 'On'}
        </Box>
      </Box>
    );
  }
  if (field.type === 'secret') {
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <span>{field.value ? 'Set' : 'Not set'}</span>
        <Box component="span" sx={hintSx}>Secret values are never shown.</Box>
      </Box>
    );
  }
  if (field.type === 'number') {
    return (
      <Box sx={lineSx}>
        <Box component="input" id={`s-${field.key}`} value={textValue(field)} readOnly title={title} sx={{ ...boxSx, width: 48 }} />
        {field.help && <Box component="span" sx={{ color: 'text.secondary' }}>{field.help}</Box>}
      </Box>
    );
  }
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
      <Box
        component="input" id={`s-${field.key}`} value={textValue(field)} placeholder="Not set" readOnly title={title}
        sx={{ ...boxSx, width: 320, maxWidth: 'calc(100% - 14px)', fontFamily: field.type === 'path' ? MONO_STACK : 'inherit', fontSize: field.type === 'path' ? 12 : 13 }}
      />
      {field.help && <Box component="span" sx={hintSx}>{field.help}</Box>}
    </Box>
  );
}

// The label column: right-aligned "Label:", nudged to the first line of its control as the design does.
const labelPad = (field) => ({ choice: '2px', boolean: 0, secret: 0 }[field.type] ?? '4px');

// A group's heading across both columns: its title, its description and, in search results, where it lives.
function GroupHeading({ title, description, where }) {
  return (
    <Box sx={{ gridColumn: '1 / -1', borderBottom: 1, borderColor: 'line.frame', pb: '4px', mt: '6px' }}>
      <Typography component="h3" sx={{ fontSize: 13, fontWeight: 600 }}>
        {where && <Box component="span" sx={{ color: 'text.secondary', fontWeight: 400 }}>{`${where} › `}</Box>}
        {title}
      </Typography>
      {description && <Box sx={hintSx}>{description}</Box>}
    </Box>
  );
}

function FieldRow({ field, note, drafts, errors, onDraft }) {
  return (
    <Box sx={{ display: 'contents' }}>
      <Box component="label" htmlFor={`s-${field.key}`} sx={{ textAlign: { sm: 'right' }, pt: labelPad(field) }}>{`${field.label}:`}</Box>
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <Control field={field} draft={drafts[field.key]} error={errors[field.key]} onDraft={onDraft} />
        {note && <Box component="span" sx={{ ...hintSx, fontStyle: 'italic' }}>{note}</Box>}
      </Box>
    </Box>
  );
}

export default function Settings() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [sections, setSections] = useState(null);
  const [error, setError] = useState(null);
  const [version, setVersion] = useState(0); // bump to load again
  const [drafts, setDrafts] = useState({}); // edited values of editable fields, by key
  const [errors, setErrors] = useState({}); // the backend's validation errors, by key ('' = not tied to a field)
  const [saving, setSaving] = useState(false);
  const [openGroups, setOpenGroups] = useState(() => new Set()); // groups whose advanced settings are shown
  const [isAdmin, setIsAdmin] = useState(false); // backups, import, export and reset are admins' (GET /auth/me)

  useEffect(() => {
    let cancelled = false;
    apiService.getMe()
      .then((me) => { if (!cancelled) setIsAdmin(me?.role === 'admin'); })
      .catch(() => { if (!cancelled) setIsAdmin(false); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    apiService.getSettingsCatalog()
      .then((list) => { if (!cancelled) { setSections(list); setError(null); } })
      .catch((err) => { if (!cancelled) { setError(errText(err)); setSections([]); } });
    return () => { cancelled = true; };
  }, [version]);

  const reload = useCallback(() => { setDrafts({}); setErrors({}); setVersion((v) => v + 1); }, []);
  const onDraft = useCallback((key, value) => {
    setDrafts((d) => ({ ...d, [key]: value }));
    setErrors((e) => { const { [key]: _dropped, ...rest } = e; return rest; });
  }, []);
  const query = searchParams.get('q') || '';
  const current = (sections || []).find((s) => s.id === searchParams.get('section')) || sections?.[0] || null;
  const setParam = (name, value) => setSearchParams((params) => {
    const next = new URLSearchParams(params);
    if (value) next.set(name, value); else next.delete(name);
    if (name === 'section') next.delete('q'); // picking a section leaves the search
    return next;
  }, { replace: true });

  const allFields = (sections || []).flatMap((s) => s.groups.flatMap((g) => g.fields));
  const byKey = Object.fromEntries(allFields.map((f) => [f.key, f]));
  const changes = changedValues(allFields, drafts);
  const hasChanges = Object.keys(changes).length > 0;
  const unsaved = sectionsWithChanges(sections || [], changes);
  const waiting = waitingForRestart(sections || []);
  const restartTabs = new Set(waiting.map((w) => w.section.id));
  const toggleGroup = (id) => setOpenGroups((open) => {
    const next = new Set(open);
    if (next.has(id)) next.delete(id); else next.add(id);
    return next;
  });
  const hits = query ? searchSettings(sections || [], query) : [];
  // What the panel shows: the search's hits (hidden fields too, with why), or the current section's groups (only the
  // fields that apply to the values on screen; a group with none left is dropped).
  const blocks = query
    ? hits.map((h) => ({ key: `${h.section.id}/${h.group.title}`, where: h.section.label, group: h.group, fields: h.fields }))
    : (current?.groups || []).map((g) => {
      const key = `${current.id}/${g.title}`;
      const applying = g.fields.filter((f) => isVisible(f, byKey, drafts));
      const { shown, folded } = splitAdvanced(applying, { open: openGroups.has(key), drafts, errors });
      const toggle = applying.some((f) => f.advanced);
      return { key, group: g, fields: shown, folded: folded.length, open: openGroups.has(key), toggle };
    }).filter((b) => b.fields.length || b.folded);
  const shownEditable = blocks.some((b) => b.fields.some((f) => f.editable));
  const save = () => {
    setSaving(true);
    apiService.updateRuntimeSettings(changes)
      .then((list) => { setSections(list); setDrafts({}); setErrors({}); })
      .catch((err) => setErrors(fieldErrors(err)))
      .finally(() => setSaving(false));
  };

  return (
    <Box sx={{ ...designPageSx(16, 20) }}>
      <PageHeading title="Settings" subtitle="The configuration in effect · set in backend/.env; a few can be changed here" />
      <ToolbarActions>
        <Tooltip title="Reload">
          <IconButton size="small" onClick={reload}><Refresh fontSize="small" /></IconButton>
        </Tooltip>
      </ToolbarActions>

      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
      {errors[''] && <Alert severity="error" sx={{ mb: 2 }}>{errors['']}</Alert>}
      {sections === null && <LinearProgress />}
      {waiting.length > 0 && (
        <Alert severity="info" sx={{ mb: 2, maxWidth: 1080, mx: 'auto' }}>
          {`Saved, waiting for an API restart: ${waiting.map((w) => `${w.field.label} (${w.section.label})`).join(', ')}.`}
        </Alert>
      )}

      {current && (
        <Paper
          variant="outlined"
          sx={{
            maxWidth: 1080, mx: 'auto', borderRadius: '12px', borderColor: 'line.frame', overflow: 'hidden',
            display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: '210px minmax(0, 1fr)' },
          }}
        >
          <Box
            component="nav" aria-label="Settings sections"
            sx={{ bgcolor: 'background.note', borderRight: { md: 1 }, borderBottom: { xs: 1, md: 0 }, borderColor: 'windowBar.line', borderBottomColor: { xs: 'windowBar.line' }, p: '12px 10px', display: 'flex', flexDirection: 'column', gap: '8px' }}
          >
            <Box
              component="input" type="search" aria-label="Search settings" placeholder="Search settings"
              value={query} onChange={(e) => setParam('q', e.target.value)}
              sx={{ ...boxSx, width: 'auto' }}
            />
            <Box role="tablist" aria-orientation="vertical" aria-label="Settings" sx={{ display: 'flex', flexDirection: { xs: 'row', md: 'column' }, flexWrap: { xs: 'nowrap', md: 'wrap' }, overflowX: { xs: 'auto', md: 'visible' }, gap: '2px' }}>
              {sections.map((s) => {
                const on = !query && s.id === current.id;
                return (
                  <Box
                    component="button" type="button" role="tab" aria-selected={on} key={s.id} onClick={() => setParam('section', s.id)}
                    title={s.description}
                    sx={{
                      display: 'flex', alignItems: 'center', gap: '8px', p: '6px 8px', borderRadius: '7px', font: 'inherit',
                      fontSize: 13, border: 0, cursor: 'pointer', textAlign: 'left', whiteSpace: { xs: 'nowrap', md: 'normal' }, flexShrink: 0,
                      bgcolor: on ? 'windowBar.tabOn' : 'transparent', color: on ? 'info.main' : 'text.primary',
                      '&:focus-visible': { outline: 2, outlineColor: 'primary.main' },
                    }}
                  >
                    <DesignIcon name={SECTION_ICONS[s.icon] || 'settingsGeneral'} size={18} strokeWidth={1.6} color={on ? 'primary.main' : 'text.secondary'} />
                    <Box component="span" sx={{ flex: 1 }}>{s.label}</Box>
                    {restartTabs.has(s.id) && (
                      <Box component="span" aria-label="waiting for a restart" title="A saved value waits for an API restart" sx={{ fontSize: 12, color: 'warning.main' }}>↻</Box>
                    )}
                    {unsaved.has(s.id) && (
                      <Box component="span" aria-label="unsaved changes" title="Unsaved changes" sx={{ width: 7, height: 7, borderRadius: '50%', bgcolor: 'primary.main' }} />
                    )}
                  </Box>
                );
              })}
            </Box>
          </Box>

          <Box
            role="tabpanel" aria-label={query ? 'Search results' : current.label}
            sx={{ p: { xs: '18px 16px', sm: '22px 40px' }, display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: '220px minmax(0, 1fr)' }, gap: '14px 16px', alignItems: 'start', fontSize: 13, alignContent: 'start' }}
          >
            <Box sx={{ gridColumn: '1 / -1' }}>
              <Typography component="h2" sx={{ fontSize: 15, fontWeight: 600 }}>
                {query ? `Settings matching “${query}”` : current.label}
              </Typography>
              {!query && current.description && <Box sx={hintSx}>{current.description}</Box>}
              {query && !hits.length && <Box sx={hintSx}>No setting matches. Search by name, variable (e.g. REDIS_URL) or help text.</Box>}
            </Box>
            {blocks.map((b) => (
              <Box key={b.key} sx={{ display: 'contents' }}>
                <GroupHeading title={b.group.title} description={b.group.description} where={b.where} />
                {b.fields.map((field) => (
                  <FieldRow
                    key={field.key} field={field} drafts={drafts} errors={errors} onDraft={onDraft}
                    note={query && !isVisible(field, byKey, drafts) ? visibilityNote(field, byKey) : ''}
                  />
                ))}
                {b.toggle && (
                  <Box sx={{ gridColumn: { sm: 2 } }}>
                    <Button size="small" sx={{ p: 0, minWidth: 0, textTransform: 'none', fontSize: 12 }} aria-expanded={b.open} onClick={() => toggleGroup(b.key)}>
                      {b.open ? 'Hide advanced settings' : `Show ${b.folded} advanced setting${b.folded === 1 ? '' : 's'}`}
                    </Button>
                  </Box>
                )}
              </Box>
            ))}
            {(shownEditable || hasChanges) && (
              <Box sx={{ gridColumn: { sm: 2 }, display: 'flex', gap: '8px', alignItems: 'center' }}>
                <Can action="admin" what="change settings"><Button size="small" variant="contained" disabled={!hasChanges || saving} onClick={save}>Save</Button></Can>
                <Button size="small" disabled={!hasChanges || saving} onClick={() => { setDrafts({}); setErrors({}); }}>
                  Discard
                </Button>
                {unsaved.size > 0 && (
                  <Box component="span" sx={hintSx}>
                    {`Unsaved changes in ${sections.filter((s) => unsaved.has(s.id)).map((s) => s.label).join(', ')}`}
                  </Box>
                )}
              </Box>
            )}
            <Box sx={{ gridColumn: { sm: 2 }, ...hintSx }}>
              {shownEditable
                ? 'Fields with a range can be changed here (admins). The others are set in backend/.env: change the variable each names and restart the API.'
                : 'These values are set in backend/.env. Change a variable (each control names it) and restart the API.'}
            </Box>
          </Box>
        </Paper>
      )}
      {isAdmin && <BackupPanel />}
    </Box>
  );
}
