// What goes into an export, as the design's list: each group and its items with a check box, a per-item option (e.g.
// full data or metadata only) as a link, and its size; then notes on what is never included, with a lock.
import { useState } from 'react';
import { Box, Link, Menu, MenuItem } from '@mui/material';
import { formatBytes } from '../../utils/format';

// "6 KB", not "6.0 KB", as the design writes sizes.
const size = (bytes) => formatBytes(bytes).replace(/\.0 /, ' ');

const rowSx = {
  display: 'flex', alignItems: 'center', gap: '10px', height: 33, borderBottom: 1, borderColor: 'gridline', fontSize: 13,
};

// The design's check box (15 px inside a 1 px line): accent fill and a white tick when on, a frame line when off.
function CheckBox({ checked, disabled, label, onChange, children }) {
  return (
    <Box
      component="button" type="button" role="checkbox" aria-checked={checked} aria-label={label} disabled={disabled}
      onClick={() => onChange?.(!checked)}
      sx={{
        font: 'inherit', width: 17, height: 17, p: 0, flexShrink: 0, borderRadius: '4px', border: 1, boxSizing: 'border-box',
        borderColor: checked ? 'primary.main' : 'line.frame', bgcolor: checked ? 'primary.fill' : 'background.paper',
        color: 'common.white', fontSize: 11, display: 'flex', alignItems: 'center', justifyContent: 'center',
        cursor: disabled ? 'default' : 'pointer', lineHeight: 'normal',
      }}
    >
      {children ?? (checked ? '✓' : '')}
    </Box>
  );
}

function OptionLink({ item, value, disabled, onChange }) {
  const [anchor, setAnchor] = useState(null);
  const current = item.options.find((o) => o.id === value);
  return (
    <>
      <Link
        component="button"
        type="button"
        underline="none"
        disabled={disabled}
        aria-label={`What to include of ${item.label}`}
        onClick={(e) => setAnchor(e.currentTarget)}
        sx={{
          color: "primary.dark",
          fontSize: 11,
          verticalAlign: 'baseline'
        }}>
        {current?.label || 'Choose…'}
      </Link>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        {item.options.map((o) => (
          <MenuItem key={o.id} selected={o.id === value} sx={{ fontSize: 12 }} onClick={() => { setAnchor(null); onChange(o.id); }}>
            {o.label}
          </MenuItem>
        ))}
      </Menu>
    </>
  );
}

const Size = ({ bytes }) => <Box component="span" sx={{ width: 70, flexShrink: 0, textAlign: 'right', fontSize: 11, color: 'text.secondary' }}>{size(bytes)}</Box>;

export default function ExportTree({ groups, excluded, choice, onGroup, onItem }) {
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column' }}>
      {groups.map((g) => {
        const on = choice.groups[g.kind];
        return (
          <Box key={g.kind} sx={{ display: 'contents' }}>
            <Box sx={rowSx}>
              <CheckBox checked={on} label={g.label} onChange={(next) => onGroup(g.kind, next)} />
              <Box component="span" sx={{ flexGrow: 1, fontWeight: 600 }}>{g.count === null || g.count === undefined ? g.label : `${g.label} (${g.count})`}</Box>
              <Size bytes={g.size_bytes} />
            </Box>
            {g.items.map((item) => {
              const c = choice.items[item.key];
              return (
                <Box key={item.key} sx={{ ...rowSx, pl: '22px', opacity: on ? 1 : 0.5 }}>
                  <CheckBox checked={on && c.included} disabled={!on} label={item.label} onChange={(next) => onItem(item.key, { ...c, included: next })} />
                  <Box component="span" sx={{ flexGrow: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.label}</Box>
                  {item.options.length > 0 && (
                    <OptionLink item={item} value={c.option} disabled={!on || !c.included} onChange={(option) => onItem(item.key, { ...c, option })} />
                  )}
                  <Size bytes={item.size_bytes} />
                </Box>
              );
            })}
          </Box>
        );
      })}
      {excluded.map((note) => (
        <Box key={note} sx={{ ...rowSx, color: 'text.tertiary' }}>
          <CheckBox checked={false} disabled label={note}>🔒</CheckBox>
          <Box component="span" sx={{ flexGrow: 1, fontWeight: 600 }}>{note}</Box>
        </Box>
      ))}
    </Box>
  );
}
