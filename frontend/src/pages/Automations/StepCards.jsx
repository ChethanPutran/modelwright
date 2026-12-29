// The WHEN → IF → THEN cards of an automation: its trigger, conditions and actions, each typed by the catalog
// (GET /automations/catalog) and edited with the catalog's field schema.
import { useState } from 'react';
import { Box, IconButton, Link, Menu, MenuItem, Paper, Stack, Tooltip, Typography } from '@mui/material';
import { Close as RemoveIcon } from '@mui/icons-material';
import SegmentedControl from '../../components/ui/SegmentedControl.jsx';
import SchemaFields from '../../components/ui/SchemaFields.jsx';
import StepNumber from '../../components/ui/StepNumber.jsx';

/** "Fri 19 Dec, 01:00" in local time. */
const checkTime = (iso) => {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const day = d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }).replace(',', '');
  return `${day}, ${d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}`;
};

/** The trigger's display labels, without those of values that just changed. */
const keepLabels = (trigger, config) => Object.fromEntries(
  Object.entries(trigger.config_labels || {}).filter(([k]) => config[k] === trigger.config?.[k]),
);

const Card = ({ heading, children }) => (
  <Paper variant="outlined" sx={{ p: '14px 16px', borderRadius: '10px', display: 'flex', flexDirection: 'column', gap: 1, minWidth: 0 }}>
    <Typography sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', lineHeight: 'normal' }}>{heading}</Typography>
    {children}
  </Paper>
);

const Arrow = () => (
  <Box aria-hidden sx={{ pt: '90px', textAlign: 'center', color: 'text.tertiary', fontSize: 18, display: { xs: 'none', lg: 'block' } }}>→</Box>
);

function AddMenu({ label, specs, onAdd }) {
  const [anchor, setAnchor] = useState(null);
  return (
    <>
      <Link component="button" underline="hover" onClick={(e) => setAnchor(e.currentTarget)}
        sx={{ alignSelf: 'flex-start', fontSize: 12, color: 'primary.dark' }}>{`+ ${label}`}</Link>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        {specs.map((s) => (
          <MenuItem key={s.id} disabled={s.disabled} onClick={() => { setAnchor(null); onAdd(s); }}>{s.label}</MenuItem>
        ))}
      </Menu>
    </>
  );
}

/** One condition or action: its summary (or catalog label); clicking it opens its fields. */
function StepItem({ step, spec, index, numbered, open, onOpen, onChange, onRemove, optionsFor }) {
  const title = step.summary || spec?.label || step.type;
  return (
    <Paper variant="outlined" sx={{ position: 'relative', borderRadius: '7px', overflow: 'hidden', '&:hover .step-remove': { visibility: 'visible' } }}>
      <Box onClick={onOpen} sx={{ display: 'flex', gap: numbered ? 1 : '6px', alignItems: numbered ? 'flex-start' : 'center', p: '7px 9px', cursor: 'pointer', fontSize: 12 }}>
        {numbered ? <StepNumber n={index + 1} size={18} state="tint" /> : <Box component="span" aria-hidden sx={{ color: 'success.main' }}>✓</Box>}
        <Box sx={{ flexGrow: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
          <Typography sx={{ fontSize: 12, fontWeight: numbered ? 600 : 400, lineHeight: 'normal' }}>{title}</Typography>
          {step.detail && <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>{step.detail}</Typography>}
        </Box>
        <Tooltip title="Remove">
          <IconButton className="step-remove" size="small" onClick={(e) => { e.stopPropagation(); onRemove(); }} aria-label="Remove"
            sx={{ visibility: 'hidden', '@media (hover: none)': { visibility: 'visible' }, position: 'absolute', top: 3, right: 3, p: 0.25, bgcolor: 'background.paper' }}>
            <RemoveIcon sx={{ fontSize: 13 }} />
          </IconButton>
        </Tooltip>
      </Box>
      {open && !!spec?.fields?.length && (
        <Box sx={{ p: 1, pt: 0.5 }}>
          <SchemaFields variant="compact" fields={spec.fields} values={step.config} valueLabels={step.config_labels} optionsFor={optionsFor}
            onChange={(config) => onChange({ ...step, config })} />
        </Box>
      )}
    </Paper>
  );
}

function StepList({ steps, specs, numbered, addLabel, onChange, optionsFor }) {
  const [openIndex, setOpenIndex] = useState(null);
  const byId = Object.fromEntries(specs.map((s) => [s.id, s]));
  return (
    <>
      {steps.map((step, i) => (
        <StepItem
          key={`${step.type}-${i}`}
          step={step}
          spec={byId[step.type]}
          index={i}
          numbered={numbered}
          open={openIndex === i}
          onOpen={() => setOpenIndex(openIndex === i ? null : i)}
          onChange={(next) => onChange(steps.map((s, j) => (j === i ? next : s)))}
          onRemove={() => onChange(steps.filter((_, j) => j !== i))}
          optionsFor={optionsFor}
        />
      ))}
      <AddMenu label={addLabel} specs={specs} onAdd={(spec) => { onChange([...steps, { type: spec.id, config: {} }]); setOpenIndex(steps.length); }} />
    </>
  );
}

export default function StepCards({ automation, catalog, onChange, optionsFor }) {
  const triggerSpec = catalog.triggers.find((t) => t.id === automation.trigger.type);
  return (
    <Box sx={{ display: 'grid', gap: '6px', alignItems: 'start', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1fr) 24px minmax(0, 1fr) 24px minmax(0, 1.15fr)' } }}>
      <Card heading="WHEN">
        <SegmentedControl
          variant="pill"
          ariaLabel="Trigger"
          value={automation.trigger.type}
          options={catalog.triggers.map((t) => ({ id: t.id, label: t.label, disabled: t.disabled }))}
          onChange={(type) => onChange({ ...automation, trigger: { type, config: {} } })}
          sx={{ display: 'flex', flexWrap: 'wrap' }}
        />
        {triggerSpec?.description && <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>{triggerSpec.description}</Typography>}
        <SchemaFields
          variant="compact"
          fields={triggerSpec?.fields}
          values={automation.trigger.config}
          valueLabels={automation.trigger.config_labels}
          optionsFor={optionsFor}
          onChange={(config) => onChange({ ...automation, trigger: { ...automation.trigger, config, config_labels: keepLabels(automation.trigger, config) } })}
        />
        {!!automation.next_checks?.length && (
          <Stack spacing={1}>
            <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>Next checks</Typography>
            {automation.next_checks.map((t) => <Typography key={t} sx={{ fontSize: 12, lineHeight: 'normal' }}>{checkTime(t)}</Typography>)}
          </Stack>
        )}
      </Card>
      <Arrow />
      <Card heading="IF">
        <StepList steps={automation.conditions} specs={catalog.conditions} addLabel="Add condition" optionsFor={optionsFor}
                  onChange={(conditions) => onChange({ ...automation, conditions })} />
      </Card>
      <Arrow />
      <Card heading="THEN">
        <StepList numbered steps={automation.actions} specs={catalog.actions} addLabel="Add action" optionsFor={optionsFor}
                  onChange={(actions) => onChange({ ...automation, actions })} />
      </Card>
    </Box>
  );
}
