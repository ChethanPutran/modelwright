// A macOS segmented control: a small exclusive choice between a few options ({ id, label, disabled?, ariaLabel? };
// `ariaLabel` names an option whose label is an icon).
// `variant="pill"` is the designs' .seg: a grey track with the chosen segment raised in white.
// `small` is the designs' smaller .seg (11 px labels, 2 px padding, no gap, the chosen label not bolded).
// `sx` is applied after the variant's styles, so it can change single properties of the segments.
// `variant="track"` is the same control as the studio toolbar's switcher draws it, with taller segments.
// `variant="plain"` is the pipeline canvas's switcher: segments side by side (no gap), 12 px apart from their text,
// the chosen one raised but not bold. `fill` stretches the segments to share the control's width (the inspector's).
import { ToggleButton, ToggleButtonGroup } from '@mui/material';

const PILL = {
  bgcolor: 'background.segTrack', borderRadius: '7px', p: '2px', gap: '2px',
  '& .MuiToggleButton-root': {
    border: 0, borderRadius: '5px !important', m: '0 !important', py: '3px', px: '10px', fontSize: 12, lineHeight: 'normal',
    color: 'text.primary', textTransform: 'none', whiteSpace: 'nowrap',
    '&.Mui-selected, &.Mui-selected:hover': { bgcolor: 'background.segOn', boxShadow: '0 1px 2px rgba(0,0,0,.12)', fontWeight: 600 },
  },
};

const TRACK = {
  ...PILL, flexShrink: 0,
  '& .MuiToggleButton-root': { ...PILL['& .MuiToggleButton-root'], whiteSpace: 'nowrap', lineHeight: 1.5 },
};

const PLAIN = {
  ...PILL, gap: 0,
  '& .MuiToggleButton-root': {
    ...PILL['& .MuiToggleButton-root'], px: '12px',
    '&.Mui-selected, &.Mui-selected:hover': { ...PILL['& .MuiToggleButton-root']['&.Mui-selected, &.Mui-selected:hover'], fontWeight: 400 },
  },
};

const SMALL = {
  gap: 0,
  '& .MuiToggleButton-root': { py: '2px', fontSize: 12, '&.Mui-selected, &.Mui-selected:hover': { fontWeight: 400 } },
};

export default function SegmentedControl({ options, value, onChange, ariaLabel, sx, variant = 'default', fill = false, small = false }) {
  let base = { pill: PILL, track: TRACK, plain: PLAIN }[variant]
    ?? { '& .MuiToggleButton-root': { py: 0.25, px: 1.25, fontSize: 12, textTransform: 'none', lineHeight: 1.6 } };
  if (fill) base = { ...base, display: 'flex', '& .MuiToggleButton-root': { ...base['& .MuiToggleButton-root'], flex: 1, px: 0 } };
  return (
    <ToggleButtonGroup
      size="small"
      exclusive
      value={value}
      aria-label={ariaLabel}
      onChange={(_, next) => { if (next !== null) onChange(next); }}
      // A control wider than a phone's row scrolls inside itself.
      sx={[{ maxWidth: '100%', overflowX: { xs: 'auto', md: 'visible' }, '& .MuiToggleButton-root': { flexShrink: { xs: 0, md: 1 } } }, base, small && SMALL, ...(Array.isArray(sx) ? sx : [sx])]}
    >
      {options.map((o) => (
        <ToggleButton
          key={String(o.id)} value={o.id} disabled={o.disabled} aria-label={o.ariaLabel}
          sx={variant === 'pill' || variant === 'plain' ? { textTransform: 'none' } : undefined}
        >
          {o.label}
        </ToggleButton>
      ))}
    </ToggleButtonGroup>
  );
}
