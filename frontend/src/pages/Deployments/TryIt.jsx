// "Try it": send one request to the deployment's model server through the API (which holds the API key) and show
// the response next to it. Images are sent base64-encoded (in `images`, or as the `image` of a captioning model, with an
// optional prompt); tables and text as JSON. Before the first
// request the response card shows the server's last one (`lastTry`). `children` go under the response (the snippet).
import { useState } from 'react';
import { Alert, Box, Button, MenuItem, TextField, Typography } from '@mui/material';
import { Panel } from '../../components/ui';
import { errorText } from '../../utils/plannedAction';
import { tryDeployment } from './api';
import { codeSx } from './codeSx';
import { bodyPlaceholder, buildTryBody, needsImage } from './tryBody';
import Can from '../../components/ui/Can.jsx';

const toBase64 = (file) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(String(reader.result).split(',')[1] || '');
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(file);
});

const fieldBorder = { borderColor: 'line.frame' };

const bodyText = (body) => (typeof body === 'string' ? body : JSON.stringify(body, null, 2));

export default function TryIt({ deploymentId, routes, inputKind, lastTry, children }) {
  const [route, setRoute] = useState(routes[0] || '');
  const [file, setFile] = useState(null);
  const [json, setJson] = useState('');
  const [prompt, setPrompt] = useState('');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const images = needsImage(inputKind);
  const asksQuestion = inputKind === 'image_text';
  const response = result?.response || (result ? null : lastTry);

  const send = async () => {
    if (images && !file) {
      setResult({ error: 'Choose an image first.' });
      return;
    }
    setBusy(true);
    try {
      const path = route.split(' ').pop();
      const body = buildTryBody({ inputKind, route: path, image: images ? await toBase64(file) : undefined, prompt, json });
      const reply = await tryDeployment(deploymentId, { route: path, body });
      setResult({ response: reply });
    } catch (err) {
      setResult({ error: err instanceof SyntaxError ? `The JSON is not valid: ${err.message}` : errorText(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <Panel variant="card"
        title="Try it"
        actions={(
          <TextField select size="small" value={route} onChange={(e) => setRoute(e.target.value)} aria-label="Route"
                     sx={{ '& .MuiOutlinedInput-notchedOutline': fieldBorder, '& .MuiInputBase-root': { borderRadius: '5px' },
                       '& .MuiInputBase-input': { py: 0, height: 24, lineHeight: '24px', fontSize: 12, pl: 1 } }}>
            {routes.map((r) => <MenuItem key={r} value={r}>{r}</MenuItem>)}
          </TextField>
        )}
      >
        {images ? (
          <Box sx={{
            height: 120, boxSizing: 'content-box', border: '1px dashed', ...fieldBorder, borderRadius: '8px', display: 'flex', flexDirection: 'column',
            alignItems: 'center', justifyContent: 'center', gap: '6px', fontSize: 12, color: 'text.secondary',
          }}>
            <span>{file ? file.name : 'Drop an image, or paste JSON'}</span>
            <Button variant="outlined" component="label" sx={{ minHeight: 26, height: 26, px: '12px', fontSize: 12 }}>
              Choose File…
              <input hidden type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] || null)} />
            </Button>
          </Box>
        ) : (
          <TextField multiline minRows={4} size="small" placeholder={bodyPlaceholder(inputKind)} value={json}
                     onChange={(e) => setJson(e.target.value)} slotProps={{ input: { sx: { fontFamily: 'monospace', fontSize: 12 } } }} />
        )}
        {asksQuestion && (
          <TextField size="small" label="Prompt (optional)" value={prompt} onChange={(e) => setPrompt(e.target.value)}
                     placeholder="empty = the question the model was trained with" />
        )}
        <Can action="deploy" what="send a test request to a deployment"><Button variant="contained" sx={{ height: 28, fontSize: 13 }} disabled={busy} onClick={send}>
          Send Request
        </Button></Can>
        {result?.error && <Alert severity="error">{result.error}</Alert>}
      </Panel>
      <Panel variant="card"
        sx={{ gap: '8px' }}
        title={(
          <Box component="span" sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            Response
            {response && (
              <Box component="span" sx={{ fontSize: 11, fontWeight: 400, color: response.status_code < 400 ? 'success.main' : 'error.main' }}>
                {`${response.status_code} · ${Math.round(response.elapsed_ms)} ms`}
              </Box>
            )}
          </Box>
        )}
      >
        {response
          ? <Box component="pre" sx={codeSx}>{bodyText(response.body)}</Box>
          : <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Send a request to see the response.</Typography>}
        {children}
      </Panel>
    </>
  );
}
