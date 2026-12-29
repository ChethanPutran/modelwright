// The result of an action ({ severity, text }) at the bottom of the window, so it is seen wherever the page is scrolled.
// An error or warning stays until it is closed; the rest goes away by itself. Long text scrolls inside the message.
import { Alert, Snackbar } from '@mui/material';

const HIDE_MS = 5000;

export default function Toast({ message, onClose }) {
  if (!message) return null;
  const stays = message.severity === 'error' || message.severity === 'warning';
  return (
    <Snackbar
      open autoHideDuration={stays ? null : HIDE_MS} anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      onClose={(_, reason) => { if (reason !== 'clickaway') onClose(); }}
    >
      <Alert
        severity={message.severity} onClose={onClose}
        sx={{
          maxWidth: 560, border: 1, borderColor: `${message.severity}.main`, boxShadow: 6,
          '& .MuiAlert-message': { maxHeight: '40vh', overflowY: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' },
        }}
      >
        {message.text}
      </Alert>
    </Snackbar>
  );
}
