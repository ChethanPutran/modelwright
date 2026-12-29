import React, { useMemo } from 'react';
import {
  FormControl, InputLabel, Select, MenuItem, FormHelperText,
  ListSubheader, Box, Chip, Typography, TextField, Divider,
} from '@mui/material';
import { SERVER_PATH, isTypedPath } from '../../../utils/serverPath';

export const ArtifactSelect = ({
  label,
  value,
  onChange,
  disabled,
  accept = [],
  artifacts = [],
  datasets = [],
  helperText = '',
  error = false,
  required = false,
}) => {
  const compatible = useMemo(
    () =>
      accept.length === 0
        ? artifacts
        : artifacts.filter((a) => accept.includes(a.kind)),
    [artifacts, accept]
  );

  // Group compatible artifacts by source stage.
  const groups = useMemo(() => {
    const map = new Map();
    compatible.forEach((a) => {
      if (!map.has(a.stageId)) {
        map.set(a.stageId, { stageName: a.stageName, items: [] });
      }
      map.get(a.stageId).items.push(a);
    });
    return [...map.values()];
  }, [compatible]);

  const selected = compatible.find((a) => a.value === value);
  // An uploaded dataset is chosen by its server path, which a stage reads as it reads any literal path.
  const chosenDataset = datasets.find((d) => d.path === value);
  // A path typed by hand: a model or dataset placed under the runtime folder outside the platform.
  const typed = isTypedPath(value, { artifacts: compatible, datasets });
  const showPathField = typed;
  const pathText = value === SERVER_PATH ? '' : (value ?? '');

  return (
    <FormControl fullWidth error={error} disabled={disabled} sx={{ mb: 2 }}>
      <InputLabel required={required}>{label}</InputLabel>
      <Select
        value={value ?? ''}
        label={label}
        onChange={onChange}
        renderValue={(val) => {
          if (!val) {
            return (
              <Typography component="span" variant="body2" sx={{
                color: "text.disabled"
              }}>— select an upstream output —
                              </Typography>
            );
          }
          if (typed) {
            return (
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Chip size="small" label="Server path" />
              </Box>
            );
          }
          if (chosenDataset) {
            return (
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Chip size="small" label="Dataset" />
                <span>{chosenDataset.name}</span>
              </Box>
            );
          }
          if (!selected) {
            // Reference is stale (upstream stage was removed).
            return (
              <Typography component="span" color="error" variant="body2">
                ⚠ missing upstream output
              </Typography>
            );
          }
          return (
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <Chip size="small" label={selected.stageName} />
              <span>{selected.outputLabel}</span>
            </Box>
          );
        }}
      >
        {groups.length === 0 && datasets.length === 0 && (
          <MenuItem disabled value="">
            <em>
              No upstream stage produces{' '}
              {accept.length ? accept.join(' / ') : 'a compatible artifact'}
            </em>
          </MenuItem>
        )}

        {groups.map((group) => [
          <ListSubheader key={`hdr-${group.stageName}`} disableSticky>
            {group.stageName}
          </ListSubheader>,
          ...group.items.map((a) => (
            <MenuItem key={a.value} value={a.value}>
              <Box sx={{ display: 'flex', justifyContent: 'space-between', width: '100%' }}>
                <span>{a.outputLabel}</span>
                <Typography component="span" variant="caption" sx={{
                  color: "text.secondary"
                }}>
                  {a.kind}
                </Typography>
              </Box>
            </MenuItem>
          )),
        ])}

        {datasets.length > 0 && [
          <ListSubheader key="hdr-datasets" disableSticky>Uploaded datasets</ListSubheader>,
          ...datasets.map((d) => (
            <MenuItem key={d.id} value={d.path}>
              <Box sx={{ display: 'flex', justifyContent: 'space-between', width: '100%', gap: 2 }}>
                <span>{d.name}</span>
                <Typography component="span" variant="caption" sx={{
                  color: "text.secondary"
                }}>{d.kind}</Typography>
              </Box>
            </MenuItem>
          )),
        ]}

        <Divider />
        <MenuItem value={SERVER_PATH}>Server path…</MenuItem>
      </Select>
      {showPathField ? (
        <TextField
          size="small"
          sx={{ mt: 1 }}
          value={pathText}
          onChange={(e) => onChange({ target: { value: e.target.value || SERVER_PATH } })}
          placeholder="/app/var/models/my-model"
          label="Path on the server"
          disabled={disabled}
        />
      ) : null}
      {helperText ? <FormHelperText>{helperText}</FormHelperText> : null}
    </FormControl>
  );
};