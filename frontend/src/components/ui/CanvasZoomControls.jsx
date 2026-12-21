// Zoom in, zoom out and fit-and-center buttons in the bottom-left corner of a canvas. Shared by the pipeline builder,
// Model Studio and the data pipeline editor; each passes its own flow instance's methods, since they use different
// React Flow versions.
import { Box, IconButton, Tooltip } from '@mui/material';
import AddRounded from '@mui/icons-material/AddRounded';
import RemoveRounded from '@mui/icons-material/RemoveRounded';
import FitScreenOutlined from '@mui/icons-material/FitScreenOutlined';

export const ZOOM_DURATION_MS = 150;
const ICON_SX = { fontSize: 18 };

export default function CanvasZoomControls({ onZoomIn, onZoomOut, onFit }) {
  const buttons = [
    { label: 'Zoom in', icon: <AddRounded sx={ICON_SX} />, onClick: onZoomIn },
    { label: 'Zoom out', icon: <RemoveRounded sx={ICON_SX} />, onClick: onZoomOut },
    { label: 'Fit and center', icon: <FitScreenOutlined sx={ICON_SX} />, onClick: onFit },
  ];
  return (
    <Box
      role="group"
      aria-label="Canvas zoom"
      // nodrag/nopan: clicks here never start a pan or a drag of the canvas underneath.
      className="nodrag nopan"
      sx={{
        position: 'absolute', left: 12, bottom: 12, zIndex: 6, display: 'flex', flexDirection: 'column',
        bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '8px', overflow: 'hidden',
        boxShadow: '0 1px 3px rgba(0,0,0,0.08)',
      }}
    >
      {buttons.map(({ label, icon, onClick }, i) => (
        <Tooltip key={label} title={label} placement="right">
          <IconButton
            aria-label={label}
            size="small"
            onClick={onClick}
            sx={{ borderRadius: 0, width: 30, height: 30, color: 'text.secondary', borderTop: i ? 1 : 0, borderColor: 'divider' }}
          >
            {icon}
          </IconButton>
        </Tooltip>
      ))}
    </Box>
  );
}
