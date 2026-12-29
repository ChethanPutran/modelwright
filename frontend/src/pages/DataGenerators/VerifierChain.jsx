// The generator's verifier chain (D25 §6): ordered checks run on generated rows; each row opens its settings. Only
// verifiers that apply to the generator's modality can be added (GET /data-generators/verifiers).
import { useState } from 'react';
import { Box, Button, IconButton, Menu, MenuItem, Typography } from '@mui/material';
import { Add as AddIcon, ArrowDownward, ArrowUpward, Close as CloseIcon, ExpandLess, ExpandMore } from '@mui/icons-material';
import SchemaFields from '../../components/ui/SchemaFields.jsx';
import { fieldLabelSx } from '../../components/ui/compactStyles';
import { addVerifier, addableVerifiers, moveVerifier, removeVerifier } from './generatorDocument';

export default function VerifierChain({ chain, verifiers, modality, onChange, disabled, errorIndex, optionsFor }) {
  const [open, setOpen] = useState(null);
  const [menu, setMenu] = useState(null);
  const addable = addableVerifiers(verifiers, modality, chain);
  return (
    <Box component="section" aria-label="Verifiers" sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Box sx={{ display: 'flex', alignItems: 'center' }}>
        <Box component="span" sx={{ ...fieldLabelSx, flexGrow: 1 }}>Verifiers</Box>
        <Button size="small" startIcon={<AddIcon />} disabled={disabled || addable.length === 0} onClick={(e) => setMenu(e.currentTarget)}>Add</Button>
        <Menu anchorEl={menu} open={Boolean(menu)} onClose={() => setMenu(null)}>
          {addable.map((v) => (
            <MenuItem key={v.id} onClick={() => { onChange(addVerifier(chain, v)); setOpen(chain.length); setMenu(null); }}>{v.name}</MenuItem>
          ))}
        </Menu>
      </Box>
      {chain.length === 0 && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>No verifiers: every generated row is kept.</Typography>}
      {chain.map((step, i) => {
        const spec = verifiers.find((v) => v.id === step.id);
        const expanded = open === i;
        return (
          <Box key={step.id} sx={{ border: 1, borderColor: errorIndex === i ? 'error.main' : 'divider', borderRadius: '8px', p: '6px 8px' }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
              <Typography sx={{ fontSize: 12, color: 'text.secondary', width: 16 }}>{i + 1}</Typography>
              <Box component="button" type="button" onClick={() => setOpen(expanded ? null : i)} aria-expanded={expanded}
                sx={{ all: 'unset', position: 'relative', cursor: 'pointer', flexGrow: 1, fontSize: 13, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 0.5 }}>
                {spec?.name || step.id}{expanded ? <ExpandLess fontSize="small" /> : <ExpandMore fontSize="small" />}
              </Box>
              <IconButton size="small" aria-label={`Move ${spec?.name} up`} disabled={disabled || i === 0} onClick={() => onChange(moveVerifier(chain, i, -1))}><ArrowUpward fontSize="inherit" /></IconButton>
              <IconButton size="small" aria-label={`Move ${spec?.name} down`} disabled={disabled || i === chain.length - 1} onClick={() => onChange(moveVerifier(chain, i, 1))}><ArrowDownward fontSize="inherit" /></IconButton>
              <IconButton size="small" aria-label={`Remove ${spec?.name}`} disabled={disabled} onClick={() => { onChange(removeVerifier(chain, i)); setOpen(null); }}><CloseIcon fontSize="inherit" /></IconButton>
            </Box>
            {expanded && spec && (
              <Box sx={{ pt: 1 }}>
                <Typography sx={{ fontSize: 12, color: 'text.secondary', mb: 1 }}>{spec.description}</Typography>
                <SchemaFields fields={spec.fields} values={step.settings} disabled={disabled} optionsFor={optionsFor}
                  onChange={(settings) => onChange(chain.map((s, j) => (j === i ? { ...s, settings } : s)))} />
              </Box>
            )}
          </Box>
        );
      })}
    </Box>
  );
}
