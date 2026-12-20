// "Export": choose groups, items and options, name the file, and build one signed .mwbundle.
import { useState } from 'react';
import { Alert, Box, Button } from '@mui/material';
import { MONO_STACK } from '../../components/Theme';
import { formatBytes } from '../../utils/format';
import { runAction } from '../../utils/plannedAction';
import { startExport } from './api';
import ExportTree from './ExportTree';
import Can from '../../components/ui/Can.jsx';

const initialChoice = (preview) => ({
  file: preview.file_name,
  groups: Object.fromEntries(preview.groups.map((g) => [g.kind, g.included])),
  items: Object.fromEntries(preview.groups.flatMap((g) => g.items.map((i) => [i.key, { key: i.key, included: i.included, option: i.option ?? null }]))),
});

/** Size with the current choices: included groups, and of those the included items (or the group as a whole). */
const totalOf = (preview, choice) => preview.groups
  .filter((g) => choice.groups[g.kind])
  .reduce((sum, g) => sum + (g.items.length ? g.items.filter((i) => choice.items[i.key].included).reduce((s, i) => s + i.size_bytes, 0) : g.size_bytes), 0);

export default function ExportPanel({ preview, onCancel }) {
  const [choice, setChoice] = useState(() => initialChoice(preview));
  const [message, setMessage] = useState(null);

  const submit = async () => {
    const body = {
      file_name: choice.file,
      groups: Object.keys(choice.groups).filter((k) => choice.groups[k]),
      items: Object.values(choice.items),
    };
    setMessage(await runAction(() => startExport(body), (r) => `Building ${choice.file} (export ${r.export_id}).`));
  };

  return (
    <>
      <Box sx={{ p: '10px 20px' }}>
        <ExportTree
          groups={preview.groups} excluded={preview.excluded} choice={choice}
          onGroup={(kind, on) => setChoice({ ...choice, groups: { ...choice.groups, [kind]: on } })}
          onItem={(key, c) => setChoice({ ...choice, items: { ...choice.items, [key]: c } })}
        />
      </Box>
      <Box sx={{ p: '10px 20px 14px', display: 'flex', flexDirection: 'column', gap: '8px', fontSize: 12 }}>
        <Box sx={{ display: 'flex', alignItems: 'center' }}>
          <Box component="span" sx={{ flexGrow: 1 }}>
            {'File: '}
            <Box component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55 }}>{choice.file}</Box>
          </Box>
          <b>{`Total ${formatBytes(totalOf(preview, choice))}`}</b>
        </Box>
        <Box component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>
          One signed file with a SHA-256 hash for every item, so the importer can check nothing was changed.
        </Box>
        <Box component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>
          Import shows a preview first: which items are new, which already exist at another version, and which names
          clash. You choose keep, replace or rename for each.
        </Box>
        {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
      </Box>
      <Box sx={{ display: 'flex', gap: '8px', justifyContent: 'flex-end', p: '12px 20px', borderTop: 1, borderColor: 'divider', bgcolor: 'background.inspector' }}>
        <Button variant="outlined" onClick={onCancel}>Cancel</Button>
        <Can action="write" what="export a bundle"><Button variant="contained" onClick={submit}>Export…</Button></Can>
      </Box>
    </>
  );
}
