// A gallery card: a tinted header strip with an optional tag, then a title, a description and a meta line.
// Used for sample projects and template-like galleries. `badge` sits right of the title; `bodySx` styles the text block; `headerSx` and `fade` (the
// gradient's end alpha as two hex digits) adjust the header strip.
import { Box, ButtonBase, Typography } from '@mui/material';

export default function MediaCard({ tint, tag, title, description, meta, disabled, selected, onClick, children, badge, headerSx, bodySx, fade = 'B3' }) {
  return (
    // A div, not a <button>: a button centres its content when the grid row stretches it.
    <ButtonBase
      component="div"
      onClick={onClick}
      disabled={disabled}
      sx={{
        display: 'flex', flexDirection: 'column', alignItems: 'stretch', justifyContent: 'flex-start', textAlign: 'left', borderRadius: '12px', font: 'inherit',
        overflow: 'hidden', border: selected ? 2 : 1, borderColor: selected ? 'primary.main' : 'divider',
        bgcolor: 'background.paper', opacity: disabled ? 0.6 : 1,
      }}
    >
      <Box sx={{ height: 80, background: `linear-gradient(135deg, ${tint}, ${tint}${fade})`, display: 'flex', alignItems: 'flex-end', p: '8px 10px', boxSizing: 'border-box', gap: 0.75, flexWrap: 'wrap', ...headerSx }}>
        {children}
        {tag && (
          <Box component="span" sx={{ fontSize: 12, fontWeight: 600, lineHeight: 'normal', px: '7px', py: '2px', borderRadius: '4px', bgcolor: 'rgba(255,255,255,0.92)', color: '#1D1D1F' }}>
            {tag}
          </Box>
        )}
      </Box>
      <Box sx={{ p: '10px 12px 12px', display: 'flex', flexDirection: 'column', gap: '3px', ...bodySx }}>
        {badge ? (
          <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal', flexGrow: 1 }}>{title}</Typography>
            {badge}
          </Box>
        ) : <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{title}</Typography>}
        {description && <Typography
          sx={{
            color: "text.secondary",
            fontSize: 12,
            lineHeight: 1.4
          }}>{description}</Typography>}
        {meta && <Typography variant="caption" sx={{ pt: '4px', lineHeight: 'normal' }}>{meta}</Typography>}
      </Box>
    </ButtonBase>
  );
}
