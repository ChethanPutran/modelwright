// The pipeline inspector (Workspace design): the selected step's name and run status, its settings as a compact
// label / control grid (the stage catalog's `inspector` form, else its main fields; a Training step only its
// stepFields, as its hyperparameters are the recipe's), the inputs wired into it, what it produces, and what the
// scheduler reserved for it. `children` replace the body (the add-stage form).
import { useState } from 'react';
import { Link as RouterLink } from 'react-router-dom';
import { Box, ButtonBase, Typography } from '@mui/material';
import SelectBox from '../../../../components/ui/SelectBox';
import { SegmentedControl } from '../../../../components/ui';
import useApiData from '../../../../hooks/useApiData';
import { getRecipe } from '../../../Recipes/api';
import { fieldLabelSx } from '../../../../components/ui/compactStyles';
import { applySuggestion, inspectorFields, inspectorStatus, resourcesText, settingText, suggestionMatches } from './canvasModel';

export const BUILDER_INSPECTOR_WIDTH = 320;

const SECTIONS = [{ id: 'settings', label: 'Settings' }, { id: 'inputs', label: 'Inputs' }, { id: 'outputs', label: 'Outputs' }];
const TONE = { success: 'success.main', info: 'info.main', warning: 'warning.main', error: 'error.main', secondary: 'text.secondary' };

// The design's plain form controls: 24 px, 1 px frame line, 5 px corners, 12 px text. They shrink to their column: a
// select is otherwise as wide as its longest option.
const CONTROL_SX = {
  minWidth: 0, maxWidth: '100%',
  height: 24, border: 1, borderColor: 'line.frame', borderRadius: '5px', fontSize: 12, fontFamily: 'inherit',
  bgcolor: 'background.paper', color: 'text.primary',
};

const CARD_SX = { display: 'flex', justifyContent: 'space-between', p: '6px 8px', bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '6px' };

// A condition or criteria box that suggests what can be written: the catalog's `suggestions` (metric names), or for
// "Run only if" (`suggest: 'step_outputs'`) the outputs of the steps before this one. A pick replaces the part being
// written (after the last `separator`); a number output is followed by ` >= ` so only the value is left to type.
function SuggestInput({ field, value, onChange, id, locked, choices }) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const text = settingText(value);
  const candidates = field.suggest === 'step_outputs' ? choices : field.suggestions || [];
  const matches = open && !locked ? suggestionMatches(text, candidates, field.separator) : [];
  const pick = (c) => {
    onChange(applySuggestion(text, c, field.separator));
    setActive(0);
  };
  const onKeyDown = (e) => {
    if (!matches.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      setActive((i) => (i + (e.key === 'ArrowDown' ? 1 : matches.length - 1)) % matches.length);
    } else if (e.key === 'Enter' || e.key === 'Tab') {
      e.preventDefault();
      pick(matches[Math.min(active, matches.length - 1)]);
    } else if (e.key === 'Escape') {
      setOpen(false);
    }
  };
  const empty = field.suggest === 'step_outputs' && !candidates.length;
  return (
    <Box sx={{ position: 'relative' }}>
      <Box component="input" id={id} disabled={locked} value={text} autoComplete="off" role="combobox"
        aria-expanded={matches.length > 0} aria-autocomplete="list" aria-controls={`${id}-list`}
        placeholder={field.placeholder || (empty ? 'Draw an arrow from an earlier step' : 'Type or pick…')}
        sx={{ ...CONTROL_SX, p: '0 6px', boxSizing: 'border-box', width: '100%' }}
        onFocus={() => setOpen(true)} onBlur={() => setOpen(false)} onKeyDown={onKeyDown}
        onChange={(e) => { onChange(e.target.value); setOpen(true); setActive(0); }} />
      {matches.length > 0 && (
        <Box component="ul" id={`${id}-list`} role="listbox" sx={{
          position: 'absolute', zIndex: 10, top: 26, right: 0, width: 'max(100%, 240px)', boxSizing: 'border-box', maxHeight: 220,
          overflowY: 'auto', overflowX: 'hidden', m: 0, p: '2px 0',
          listStyle: 'none', bgcolor: 'background.paper', border: 1, borderColor: 'line.frame', borderRadius: '5px', boxShadow: 2,
        }}
        >
          {matches.map((c, i) => (
            <Box component="li" key={c.value} role="option" aria-selected={i === active}
              onMouseDown={(e) => { e.preventDefault(); pick(c); }}
              sx={{
                p: '3px 8px', cursor: 'pointer', bgcolor: i === active ? 'action.hover' : 'transparent',
                '& > span': { display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
              }}
            >
              <Box component="span" sx={{ fontFamily: 'monospace' }} title={c.value}>{c.value}</Box>
              {c.label && <Box component="span" sx={{ color: 'text.secondary', fontSize: 12 }}>{c.label}</Box>}
            </Box>
          ))}
        </Box>
      )}
    </Box>
  );
}

// A select whose choices come from the API (the catalog's `optionsUrl`, which the stage definitions turn into
// `fetch_endpoint`) is loaded here; one with fixed `options` needs no request.
function Control({ field, value, onChange, id, locked, columns = [], choices = [] }) {
  const dynamic = !field.options?.length && typeof field.fetch_endpoint === 'function';
  const loaded = useApiData(() => (dynamic ? field.fetch_endpoint() : null), dynamic ? `inspector-options|${field.key}` : null);
  if (field.suggest || field.suggestions) {
    return <SuggestInput field={field} value={value} onChange={onChange} id={id} locked={locked} choices={choices} />;
  }
  // A column setting (target, time) chooses from the columns of the data the step reads, once they are known.
  if (field.columns && columns.length) {
    const names = columns.map((c) => c.name);
    return (
      <SelectBox dense id={id} disabled={locked} value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
        <option value="">{field.placeholder || 'Choose…'}</option>
        {value && !names.includes(value) && <option value={value}>{`${value} (not in the data)`}</option>}
        {columns.map((c) => <option key={c.name} value={c.name}>{c.type ? `${c.name} · ${c.type}` : c.name}</option>)}
      </SelectBox>
    );
  }
  if ((field.type === 'select' || field.type === 'multiselect') && field.as !== 'input') {
    const options = dynamic ? (Array.isArray(loaded.data) ? loaded.data : []) : field.options || [];
    return (
      <SelectBox dense id={id} disabled={locked} value={value ?? ''} onChange={(e) => onChange(e.target.value)}
        title={options.find((o) => String(o.value) === String(value ?? ''))?.label}>
        {dynamic && !options.some((o) => o.value === '') && (
          <option value="">{loaded.loading ? 'Loading…' : loaded.error ? 'Could not load' : options.length ? 'Choose…' : 'None available'}</option>
        )}
        {options.map((o) => <option key={String(o.value)} value={o.value} disabled={o.disabled}>{o.label}</option>)}
      </SelectBox>
    );
  }
  if (field.type === 'textarea') {
    return (
      <Box component="textarea" id={id} disabled={locked} rows={field.rows || 3} value={settingText(value)}
        placeholder={field.placeholder || undefined}
        sx={{ ...CONTROL_SX, height: 'auto', p: '4px 6px', resize: 'vertical', fontFamily: 'inherit', boxSizing: 'border-box', width: '100%' }}
        onChange={(e) => onChange(e.target.value)} />
    );
  }
  const numeric = field.type === 'number' || field.type === 'slider';
  return (
    <Box component="input" id={id} disabled={locked} value={settingText(value)} sx={{ ...CONTROL_SX, p: '0 6px', height: 26, boxSizing: 'border-box', width: '100%' }}
      onChange={(e) => {
        const raw = e.target.value;
        onChange(numeric && raw !== '' && Number.isFinite(Number(raw)) ? Number(raw) : raw);
      }} />
  );
}

function Toggle({ field, value, onChange, id, locked }) {
  const on = typeof value === 'number' ? value > 0 : Boolean(value);
  const label = field.label.replace('{value}', settingText(value));
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
      <input id={id} type="checkbox" checked={on} disabled={locked}
        onChange={(e) => onChange(typeof value === 'number' ? (e.target.checked ? field.default || 1 : 0) : e.target.checked)} />
      <label htmlFor={id}>{label}</label>
    </Box>
  );
}

// What can feed an input instead of the arrow: `choices` ([{ value, label, group }]) from inputChoices. The empty value
// leaves it to the arrow into the step.
function InputPicker({ w, choices, onChange }) {
  const groups = [...new Set(choices.map((c) => c.group))];
  const arrowLabel = w.fromId && !w.explicit ? `From the arrow: ${w.fromName}` : w.status === 'missing' ? 'Choose…' : 'From the arrow';
  const value = w.value || '';
  return (
    <SelectBox dense aria-label={w.input} value={value} onChange={(e) => onChange(e.target.value)}
      sx={{ maxWidth: 170, color: w.status === 'missing' && !value ? 'error.main' : 'text.primary' }}>
      <option value="">{arrowLabel}</option>
      {value && !choices.some((c) => c.value === value) && <option value={value}>{w.literal || value}</option>}
      {groups.map((g) => (
        <optgroup key={g} label={g}>
          {choices.filter((c) => c.group === g).map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
        </optgroup>
      ))}
    </SelectBox>
  );
}

function WiredInputs({ wired, onSelect, inputChoices, onInputChange }) {
  if (!wired.length) return null;
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
      <Box component="span" sx={fieldLabelSx}>Inputs</Box>
      {wired.map((w) => (w.field && inputChoices && onInputChange ? (
        <Box key={w.field} sx={{ ...CARD_SX, alignItems: 'center', gap: '6px' }}>
          <span>{w.input}</span>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '4px', minWidth: 0 }}>
            <InputPicker w={w} choices={inputChoices(w.field)} onChange={(v) => onInputChange(w.field, v)} />
            {w.fromId && (
              <ButtonBase disableRipple aria-label={`Open ${w.fromName}`} title={`Open ${w.fromName}`} onClick={() => onSelect(w.fromId)}
                sx={{ color: 'info.main', fontSize: 12, fontFamily: 'inherit', lineHeight: 'normal' }}>›</ButtonBase>
            )}
          </Box>
        </Box>
      ) : (
        <Box key={`${w.input}-${w.fromId || w.literal || w.status}`} sx={CARD_SX}>
          <span>{w.input}</span>
          {w.fromId && (
            <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
              <ButtonBase disableRipple onClick={() => onSelect(w.fromId)} sx={{ color: 'info.main', fontSize: 12, fontFamily: 'inherit', lineHeight: 'normal' }}>{`${w.fromName} ›`}</ButtonBase>
              {w.through && <Box component="span" sx={{ color: 'text.secondary', fontSize: 12 }}>dashed arrow: read through the steps between</Box>}
            </Box>
          )}
          {!w.fromId && w.literal && (
            <Box component="span" title={w.literal} sx={{ color: 'text.secondary', maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{w.literal}</Box>
          )}
          {!w.fromId && !w.literal && w.status === 'missing' && (
            <Box component="span" sx={{ color: 'error.main' }}>{`No step supplies ${w.kind || 'this'}`}</Box>
          )}
          {!w.fromId && !w.literal && w.status === 'optional' && <Box component="span" sx={{ color: 'text.secondary' }}>not used</Box>}
        </Box>
      )))}
    </Box>
  );
}

export default function StageInspector({
  node, def, wired = [], resources, onSelect, onChange, actions, children, inputChoices = null, inputColumns = [], runId = null,
  conditionChoices = [],
}) {
  const [section, setSection] = useState('settings');
  const { title, values, controls, toggles, advanced = [] } = inspectorFields(def, node?.settings);
  const status = inspectorStatus(node?.run);
  // A step that names a recipe takes the settings the recipe holds from it at run start (D22 §4.1), so they are shown
  // locked here: change them in the recipe, or save a new revision of it.
  const recipeId = node?.settings?.recipe || '';
  const recipe = useApiData(() => (recipeId ? getRecipe(recipeId) : null), `inspector-recipe|${recipeId}`);
  const owned = new Set(recipeId && recipe.data ? Object.keys(recipe.data.settings || {}) : []);
  const set = (key) => (v) => onChange?.({ ...(node?.settings || {}), [key]: v });

  return (
    <Box component="aside" aria-label="Inspector" sx={{
      flex: { xs: 'none', md: `0 0 ${BUILDER_INSPECTOR_WIDTH}px` }, borderLeft: 1, borderLeftWidth: { xs: 0, md: 1 }, borderTop: 1, borderTopWidth: { xs: 1, md: 0 }, borderColor: 'divider', bgcolor: 'background.inspector',
      p: '14px 16px', boxSizing: 'border-box', display: 'flex', flexDirection: 'column', gap: '14px', fontSize: 12,
      lineHeight: 'normal', overflowY: 'auto',
      // The pane keeps its width whatever its options say, so the canvas always has the rest (ISS-0666).
      minWidth: 0,
    }}
    >
      {children || (!node ? (
        <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>
          Select a step on the canvas, or pick a stage to add it.
        </Typography>
      ) : (
        <>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
            <Typography component="h2" sx={{ fontSize: 15, fontWeight: 700, lineHeight: 'normal' }}>{node.name}</Typography>
            <Box component="span" sx={{ color: TONE[status.tone] }}>{`${status.mark} ${status.text}`}</Box>
          </Box>
          {node.run?.status === 'failed' && (
            <Box role="alert" sx={{ display: 'flex', flexDirection: 'column', gap: '6px', p: '8px 10px', border: 1, borderColor: 'error.main', borderRadius: '6px', bgcolor: 'background.paper' }}>
              <Box component="span" sx={{ color: 'error.main', wordBreak: 'break-word' }}>{node.error || 'This step failed.'}</Box>
              {runId && (
                <Box sx={{ display: 'flex', gap: '12px' }}>
                  <Box component={RouterLink} to={`/dashboard?tab=logs&run=${encodeURIComponent(runId)}`} sx={{ color: 'info.main' }}>View logs</Box>
                  <Box component={RouterLink} to={`/runs/${encodeURIComponent(runId)}/failure?step=${encodeURIComponent(node.id)}`} sx={{ color: 'info.main' }}>Why it failed</Box>
                </Box>
              )}
            </Box>
          )}
          <SegmentedControl variant="plain" fill ariaLabel="Inspector section" value={section} options={SECTIONS} onChange={setSection} />
          {section === 'settings' && (
            <>
              <WiredInputs wired={wired} onSelect={onSelect} inputChoices={inputChoices} onInputChange={(key, v) => set(key)(v)} />
              {controls.length > 0 && (
                <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: '8px 10px', alignItems: 'center' }}>
                  <Box component="span" sx={{ ...fieldLabelSx, gridColumn: '1 / -1' }}>{title}</Box>
                  {controls.map((f) => (
                    <Box key={f.key} sx={{ display: 'contents' }}>
                      <label htmlFor={`insp-${f.key}`}>{f.label}</label>
                      <Control id={`insp-${f.key}`} field={f} value={values[f.key]} onChange={set(f.key)} locked={owned.has(f.key)} columns={inputColumns} choices={conditionChoices} />
                    </Box>
                  ))}
                </Box>
              )}
              {toggles.length > 0 && (
                <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  {toggles.map((f) => <Toggle key={f.key} id={`insp-${f.key}`} field={f} value={values[f.key]} onChange={set(f.key)} locked={owned.has(f.key)} />)}
                </Box>
              )}
              {advanced.length > 0 && (
                <Box component="details" sx={{ '& > summary': { cursor: 'pointer', ...fieldLabelSx } }}>
                  <Box component="summary">Advanced</Box>
                  <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: '8px 10px', alignItems: 'center', mt: '8px' }}>
                    {advanced.map((f) => (f.as === 'toggle' ? (
                      <Box key={f.key} sx={{ gridColumn: '1 / -1' }}>
                        <Toggle id={`insp-${f.key}`} field={f} value={values[f.key]} onChange={set(f.key)} locked={owned.has(f.key)} />
                      </Box>
                    ) : (
                      <Box key={f.key} sx={{ display: 'contents' }}>
                        <label htmlFor={`insp-${f.key}`} title={f.helperText}>{f.label}</label>
                        <Control id={`insp-${f.key}`} field={f} value={values[f.key]} onChange={set(f.key)} locked={owned.has(f.key)} columns={inputColumns} choices={conditionChoices} />
                      </Box>
                    )))}
                  </Box>
                </Box>
              )}
              {def?.stepFields && !recipeId && (
                <Box sx={{ color: 'text.secondary' }}>
                  The hyperparameters come from the recipe the step names; with none, the defaults are used.
                </Box>
              )}
              {recipe.data && [...controls, ...toggles].some((f) => owned.has(f.key)) && (
                <Box sx={{ color: 'text.secondary' }}>
                  {`Locked settings come from the recipe "${recipe.data.name}" (revision ${node.settings.recipe_revision && node.settings.recipe_revision !== 'latest' ? node.settings.recipe_revision : `${recipe.data.revision}, the latest`}). Change them in the recipe.`}
                </Box>
              )}
              {actions}
            </>
          )}
          {section === 'inputs' && (wired.length
            ? <WiredInputs wired={wired} onSelect={onSelect} inputChoices={inputChoices} onInputChange={(key, v) => set(key)(v)} />
            : <Box component="span" sx={{ color: 'text.secondary' }}>Nothing is wired into this step.</Box>)}
          {section === 'outputs' && (
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <Box component="span" sx={fieldLabelSx}>Produces</Box>
              {(def?.produces || []).map((p) => (
                <Box key={p.kind} sx={CARD_SX}><span>{p.label}</span><Box component="span" sx={{ color: 'text.secondary' }}>{p.kind}</Box></Box>
              ))}
            </Box>
          )}
          {resources && (
            <Box sx={{ mt: 'auto', p: '10px', bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '8px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <Box component="span" sx={fieldLabelSx}>Reserved resources</Box>
              <span>{resourcesText(resources)}</span>
            </Box>
          )}
        </>
      ))}
    </Box>
  );
}
