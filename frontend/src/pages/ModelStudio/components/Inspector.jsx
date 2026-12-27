// Inspector (d10 §6): parameter form generated from the component's JSON Schema, graph input types, graph summary.
import { useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Divider,
  IconButton,
  InputBase,
  Link,
  MenuItem,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import {
  Add,
  AutoFixHigh,
  DeleteOutline,
} from '@mui/icons-material';
import {
  DEFINITION_PARAM_TYPES,
  IDENTIFIER,
  GRAPH_IN,
  GRAPH_OUT,
  definitionRole,
  editingName,
  sourceText,
} from '../mgirOps.js';
import { formatBytes, formatCount } from '../../../utils/format';
import DesignIcon from '../../../components/ui/DesignIcon.jsx';
import { MONO_STACK } from '../../../components/Theme';
import { plural } from './views/viewUtils.js';


/** Text input that keeps its own draft and commits on blur or Enter. Re-keyed when the stored value changes. */
const DraftField = ({ value, onCommit, error, helperText, ...props }) => {
  const [draft, setDraft] = useState(value ?? '');
  const commit = () => {
    if (String(draft) !== String(value ?? '')) onCommit(draft);
  };
  return (
    <TextField
      size="small"
      fullWidth
      value={draft}
      error={Boolean(error)}
      helperText={error || helperText}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.target.blur();
      }}
      {...props}
    />
  );
};

const parseInts = (text) =>
  String(text)
    .split(/[,\s]+/)
    .filter(Boolean)
    .map((t) => Number(t));

const toText = (value) => {
  if (Array.isArray(value)) return value.join(', ');
  if (value && typeof value === 'object') return JSON.stringify(value);
  return value ?? '';
};

/** Convert the text a user typed into the value the schema expects; invalid text is kept so the validator reports it. */
const parseValue = (kind, text) => {
  const raw = String(text).trim();
  if (raw === '') return undefined;
  if (raw.startsWith('=')) return raw;
  if (kind === 'int' || kind === 'optional_int' || kind === 'float') {
    const n = Number(raw);
    return Number.isNaN(n) ? raw : n;
  }
  if (kind === 'padding' && (raw === 'same' || raw === 'valid')) return raw;
  if (kind === 'int_or_pair' || kind === 'padding') {
    const ints = parseInts(raw);
    if (ints.some(Number.isNaN)) return raw;
    return ints.length === 1 ? ints[0] : ints;
  }
  if (kind === 'int_list') {
    const ints = parseInts(raw);
    return ints.some(Number.isNaN) ? raw : ints;
  }
  if (kind === 'json') {
    try {
      return JSON.parse(raw);
    } catch {
      return raw;
    }
  }
  return raw;
};

const inferredValue = (inferFrom, node, report) => {
  if (!inferFrom || !report) return undefined;
  const [port, axisText] = inferFrom.split(':');
  const edge = report.edges?.find((e) => e.dst === `${node.id}:${port}`);
  const example = edge?.type?.example;
  if (!example) return undefined;
  const axis = Number(axisText);
  const value = example[axis < 0 ? example.length + axis : axis];
  return typeof value === 'number' ? value : undefined;
};

// The Studio design's inspector: a two-column grid of labels and 24 px fields, then cards for shapes and cost.
const PANEL = { p: '14px 16px', display: 'flex', flexDirection: 'column', gap: '14px', fontSize: 12 };
const FIELD = {
  height: 24, px: '6px', border: 1, borderColor: 'graph.field', borderRadius: '5px', fontSize: 12, bgcolor: 'background.paper',
  '&.Mui-error': { borderColor: 'error.main' }, '& input': { p: 0 },
};
const SECTION = { gridColumn: '1 / -1', fontSize: 11, fontWeight: 600, color: 'text.secondary' };
const CARD = { p: '10px', bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '8px', display: 'flex', flexDirection: 'column', gap: '6px' };
const MONO = { fontFamily: MONO_STACK, fontSize: 11, whiteSpace: 'pre' };
const LINK = { fontSize: 11, p: 0, minHeight: 0, minWidth: 0 };

/** "in_channels" → "In channels" */
const humanize = (name) => {
  const t = name.replace(/_/g, ' ');
  return t.charAt(0).toUpperCase() + t.slice(1);
};

/** A 24 px text field with its own draft, committed on blur or Enter. Re-keyed when the stored value changes. */
const CompactField = ({ value, onCommit, error, sx, ...props }) => {
  const [draft, setDraft] = useState(value ?? '');
  return (
    <InputBase
      value={draft}
      error={Boolean(error)}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => String(draft) !== String(value ?? '') && onCommit(draft)}
      onKeyDown={(e) => e.key === 'Enter' && e.target.blur()}
      sx={{ ...FIELD, ...sx }}
      {...props}
    />
  );
};

const ParamField = ({ name, prop, node, report, problems, onChange }) => {
  const kind = prop['x-kind'];
  const value = node.params?.[name];
  const isExpression = typeof value === 'string' && value.startsWith('=');
  const shown = value === undefined ? prop.default : value;
  const problem = problems.find((d) => d.param === name);
  const auto = inferredValue(prop['x-infer-from'], node, report);
  const id = `param-${node.id}-${name}`;
  let control;
  if (kind === 'bool' && !isExpression) {
    control = (
      <Checkbox id={id} size="small" checked={Boolean(shown)} onChange={(e) => onChange(name, e.target.checked)} sx={{ p: 0, justifySelf: 'start' }} />
    );
  } else if (kind === 'enum' && !isExpression) {
    control = (
      <Box
        component="select"
        id={id}
        value={shown ?? ''}
        onChange={(e) => onChange(name, e.target.value)}
        sx={{ height: 24, border: 1, borderColor: 'graph.field', borderRadius: '5px', font: 'inherit', fontSize: 12, bgcolor: 'background.paper', color: 'text.primary' }}
      >
        {(prop.enum || []).map((option) => <option key={option} value={option}>{option}</option>)}
      </Box>
    );
  } else {
    control = (
      <CompactField
        key={`${node.id}.${name}.${JSON.stringify(value)}`}
        id={id}
        value={toText(shown)}
        error={problem?.message}
        title={problem?.message || `${prop.description || name}. Type =expression to compute it from block parameters.`}
        onCommit={(text) => onChange(name, parseValue(kind, text))}
        sx={{ fontFamily: isExpression ? MONO_STACK : undefined }}
        endAdornment={auto !== undefined && auto !== value ? (
          <Tooltip title={`Use ${auto} from the incoming shape`}>
            <IconButton size="small" onClick={() => onChange(name, auto)} sx={{ p: 0 }} aria-label={`Use ${auto}`}>
              <AutoFixHigh sx={{ fontSize: 14 }} />
            </IconButton>
          </Tooltip>
        ) : null}
      />
    );
  }
  return (
    <>
      <Box component="label" htmlFor={id} title={prop.description || ''} sx={{ lineHeight: 1.35 }}>{humanize(name)}</Box>
      {control}
      {problem && <Typography sx={{ gridColumn: '1 / -1', fontSize: 11, color: 'error.main', mt: '-4px' }}>{problem.message}</Typography>}
    </>
  );
};

/** "[B, 256, 14, 14]" from a validator type. */
const shapeOf = (t) => (t?.shape ? `[${t.shape.join(', ')}]` : t?.label || '');

const ShapeList = ({ outputs }) =>
  Object.entries(outputs || {}).map(([port, t]) => (
    <Box key={port} component="span" sx={MONO}>{port} {t.dtype} {shapeOf(t)}</Box>
  ));

const countInstances = (pkg, op) =>
  Object.values(pkg?.definitions || {}).reduce((n, def) => n + def.nodes.filter((x) => x.op === op).length, 0);

const DTYPE_BYTES = { float64: 8, int64: 8, float32: 4, int32: 4, float16: 2, bfloat16: 2, int8: 1, uint8: 1, bool: 1 };

const NodeInspector = ({ pkg, node, manifest, report, problems, taken, onParam, onRename, onDelete, onOpen, onExpand, peeking, onPeek }) => {
  const schema = manifest?.params_schema || { properties: {}, required: [] };
  const order = schema['x-order'] || Object.keys(schema.properties || {});
  const info = report?.nodes?.[node.id];
  const nodeProblems = problems.filter((d) => !d.param);
  const inputs = (report?.edges || []).filter((e) => e.dst.startsWith(`${node.id}:`));
  const outputs = Object.entries(info?.outputs || {});
  const total = report?.summary?.parameters;
  const source = sourceText(node);
  const activation = outputs.reduce((sum, [, t]) => sum + (t.example || []).reduce((a, b) => a * b, 1) * (DTYPE_BYTES[t.dtype] || 4), 0);
  const lines = [
    ...inputs.map((e) => `in  ${inputs.length > 1 ? `${e.dst.split(':')[1]} ` : ''}${shapeOf(e.type)}`),
    ...outputs.map(([port, t]) => `out ${outputs.length > 1 ? `${port} ` : ''}${shapeOf(t)}`),
  ];
  return (
    <Box sx={PANEL}>
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
        <Typography sx={{ fontSize: 15, fontWeight: 700, display: 'flex', alignItems: 'center', gap: '7px' }}>
          <DesignIcon name={manifest?.ui?.icon || 'components'} size={16} color="primary.main" />
          {manifest?.label || node.op}
        </Typography>
        <Box sx={{ display: 'flex', alignItems: 'center', color: 'text.secondary', minWidth: 0 }}>
          {manifest?.subgraph ? (
            <span>Reusable block · {plural(countInstances(pkg, node.op), 'instance')}</span>
          ) : (
            <CompactField
              key={`id.${node.id}`}
              value={node.id}
              title="Node id: the Python attribute name. Click to rename."
              inputProps={{ 'aria-label': 'Node id' }}
              onCommit={(text) => {
                const name = text.trim();
                if (IDENTIFIER.test(name) && !taken.has(name)) onRename(name);
              }}
              sx={{ height: 'auto', border: 0, px: 0, bgcolor: 'transparent', color: 'text.secondary', width: '100%' }}
            />
          )}
        </Box>
      </Box>
      {nodeProblems.map((d, i) => (
        <Typography key={i} sx={{ fontSize: 12, color: d.severity === 'warning' ? 'warning.main' : 'error.main' }}>{d.message}</Typography>
      ))}
      {info?.backing === 'library' && (
        <Typography sx={{ fontSize: 12, color: 'text.secondary', overflowWrap: 'anywhere' }}>{info.backing_note}</Typography>
      )}
      <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 188px', gap: '8px 10px', alignItems: 'center' }}>
        <Box component="span" sx={SECTION}>Parameters</Box>
        {order.length === 0 && <Box component="span" sx={{ gridColumn: '1 / -1', color: 'text.secondary' }}>No parameters.</Box>}
        {order.map((name) => (
          <ParamField key={name} name={name} prop={schema.properties[name]} node={node} report={report} problems={problems} onChange={onParam} />
        ))}
      </Box>
      {info && lines.length > 0 && (
        <Box sx={CARD}>
          <Box component="span" sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary' }}>Shapes</Box>
          <Box component="span" sx={MONO}>{lines.join('\n')}</Box>
        </Box>
      )}
      {info && (
        <Box sx={CARD}>
          <Box component="span" sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary' }}>Cost</Box>
          <span>{formatCount(info.params ?? 0)} parameters{total ? ` (${Math.round(((info.params ?? 0) / total) * 100)}%)` : ''}</span>
          {activation > 0 && (
            <span>Activations {formatBytes(activation)}{report?.summary?.batch_example ? ` at batch ${report.summary.batch_example}` : ''}</span>
          )}
        </Box>
      )}
      {source && (
        <Box sx={CARD}>
          <Box component="span" sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary' }}>Source</Box>
          <span>{source}</span>
          {node['x-source'].quote && (
            <Box component="span" sx={{ color: 'text.secondary', overflowWrap: 'anywhere' }}>“{String(node['x-source'].quote)}”</Box>
          )}
        </Box>
      )}
      {manifest?.subgraph && <Button variant="outlined" onClick={onOpen} sx={{ fontSize: 12, minHeight: 28 }}>Open block</Button>}
      <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap', mt: '-6px' }}>
        {manifest?.subgraph && (
          <Tooltip title="Show the block's nodes here, read-only, without changing the graph">
            <Button size="small" variant="text" onClick={onPeek} sx={LINK}>{peeking ? 'Collapse' : 'Show inside'}</Button>
          </Tooltip>
        )}
        {manifest?.subgraph && (
          <Tooltip title="Replace this instance with a copy of the block's nodes (undo with Ctrl+Z)">
            <Button size="small" variant="text" onClick={onExpand} sx={LINK}>Inline</Button>
          </Tooltip>
        )}
        {manifest?.docs_url && <Link href={manifest.docs_url} target="_blank" rel="noreferrer" sx={{ fontSize: 11 }}>PyTorch docs</Link>}
        <Tooltip title="Delete node (Del)">
          <Button size="small" variant="text" color="error" onClick={onDelete} sx={LINK}>Delete</Button>
        </Tooltip>
      </Box>
    </Box>
  );
};

const symbolsIn = (shape) =>
  [...new Set((shape || []).flatMap((d) => (typeof d === 'string' ? d.match(/[A-Za-z_][A-Za-z0-9_]*/g) || [] : [])))];

const InputInspector = ({ port, dtypes, symbols, report, onRename, onType, onSymbol, onDelete, taken }) => {
  const shape = port.type?.shape || [];
  const problems = (report?.diagnostics || []).filter((d) => d.port === port.name && !d.node);
  return (
    <Box sx={PANEL}>
      <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
          Graph input
        </Typography>
        <IconButton size="small" onClick={onDelete}>
          <DeleteOutline fontSize="small" />
        </IconButton>
      </Box>
      <DraftField
        key={`in.${port.name}`}
        label="Name (forward() argument)"
        value={port.name}
        onCommit={(text) => {
          const name = text.trim();
          if (IDENTIFIER.test(name) && !taken.has(name)) onRename(name);
        }}
      />
      <TextField
        select
        size="small"
        label="dtype"
        value={port.type?.dtype || 'float32'}
        onChange={(e) => onType({ dtype: e.target.value })}
      >
        {dtypes.map((d) => (
          <MenuItem key={d} value={d}>
            {d}
          </MenuItem>
        ))}
      </TextField>
      <DraftField
        key={`shape.${port.name}.${JSON.stringify(shape)}`}
        label="Shape"
        value={shape.join(', ')}
        helperText="Integers or symbols, e.g. B, 3, H, W. B is the batch."
        onCommit={(text) =>
          onType({
            shape: String(text)
              .split(',')
              .map((t) => t.trim())
              .filter(Boolean)
              .map((t) => (/^\d+$/.test(t) ? Number(t) : t)),
          })
        }
      />
      {problems.map((d, i) => (
        <Alert key={i} severity="error" sx={{ py: 0 }}>
          {d.message}
        </Alert>
      ))}
      {symbolsIn(shape).length > 0 && (
        <>
          <Divider textAlign="left">
            <Typography variant="caption">Example sizes (for shapes and estimates)</Typography>
          </Divider>
          {symbolsIn(shape).map((name) => (
            <DraftField
              key={`sym.${name}.${symbols?.[name]?.example}`}
              label={name}
              type="number"
              value={symbols?.[name]?.example ?? report?.symbols?.[name] ?? ''}
              onCommit={(text) => {
                const n = Number(text);
                if (Number.isInteger(n) && n > 0) onSymbol(name, n);
              }}
            />
          ))}
        </>
      )}
    </Box>
  );
};

const OutputInspector = ({ port, report, onRename, onDelete, taken }) => (
  <Box sx={PANEL}>
    <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
      <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
        Graph output
      </Typography>
      <IconButton size="small" onClick={onDelete}>
        <DeleteOutline fontSize="small" />
      </IconButton>
    </Box>
    <DraftField
      key={`out.${port.name}`}
      label="Name"
      value={port.name}
      onCommit={(text) => {
        const name = text.trim();
        if (IDENTIFIER.test(name) && !taken.has(name)) onRename(name);
      }}
    />
    {report?.outputs?.[port.name] ? (
      <ShapeList outputs={{ [port.name]: report.outputs[port.name] }} />
    ) : (
      <Typography variant="body2" sx={{ color: 'text.secondary' }}>
        Connect the last node to this output.
      </Typography>
    )}
  </Box>
);

const TARGET_FIELDS = ['backend', 'device', 'precision'];

// Run target for validation passes P4/P5: one select per GraphTarget field, options and defaults from its JSON Schema.
const TargetFields = ({ schema, target, onTarget, info }) => {
  const props = schema?.properties || {};
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 188px', gap: '8px 10px', alignItems: 'center' }}>
      <Box component="span" sx={SECTION}>Run target</Box>
      {TARGET_FIELDS.filter((f) => props[f]?.enum).map((f) => (
        <Box key={f} sx={{ display: 'contents' }}>
          <Box component="label" htmlFor={`target-${f}`} title={props[f].description || ''}>{props[f].title || f}</Box>
          <Box
            component="select"
            id={`target-${f}`}
            value={target[f] ?? props[f].default}
            onChange={(e) => onTarget({ ...target, [f]: e.target.value })}
            sx={{ height: 24, border: 1, borderColor: 'graph.field', borderRadius: '5px', font: 'inherit', fontSize: 12, bgcolor: 'background.paper', color: 'text.primary' }}
          >
            {props[f].enum.map((v) => <option key={v} value={v}>{v}</option>)}
          </Box>
        </Box>
      ))}
      {info && (
        <Box component="span" sx={{ gridColumn: '1 / -1', fontSize: 11, color: 'text.secondary' }}>
          {info.resolved_device.toUpperCase()}, {formatBytes(info.device_memory_bytes)}
          {info.training_bytes_estimate != null ? `; training needs about ${formatBytes(info.training_bytes_estimate)}` : ''}
        </Box>
      )}
    </Box>
  );
};

const GraphSummary = ({ pkg, report, onRename, targetSchema, target, onTarget }) => {
  const s = report?.summary;
  return (
    <Box sx={PANEL}>
      <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
        Model
      </Typography>
      <DraftField
        key={`name.${pkg.name}`}
        label="Model name"
        value={pkg.name}
        onCommit={(text) => text.trim() && onRename(text.trim())}
        helperText="Used for the generated class name"
      />
      {s && (
        <Box sx={{ display: 'grid', gridTemplateColumns: 'auto 1fr', columnGap: 2, rowGap: 0.5 }}>
          <Typography variant="body2" sx={{ color: 'text.secondary' }}>Parameters</Typography>
          <Typography variant="body2">{s.parameters.toLocaleString()}</Typography>
          <Typography variant="body2" sx={{ color: 'text.secondary' }}>Weights</Typography>
          <Typography variant="body2">{formatBytes(s.weights_bytes)}</Typography>
          <Typography variant="body2" sx={{ color: 'text.secondary' }}>Activations</Typography>
          <Typography variant="body2">
            {s.activation_bytes == null ? '—' : formatBytes(s.activation_bytes)}
            {s.batch_example ? ` at B = ${s.batch_example}` : ''}
          </Typography>
          <Typography variant="body2" sx={{ color: 'text.secondary' }}>Training memory</Typography>
          <Typography variant="body2">
            {s.training_bytes_estimate == null ? '—' : `≈ ${formatBytes(s.training_bytes_estimate)}`}
          </Typography>
        </Box>
      )}
      {s?.note && (
        <Typography variant="caption" sx={{ color: 'text.secondary' }}>
          {s.note}
        </Typography>
      )}
      <Typography variant="caption" sx={{ color: 'text.secondary' }}>
        Select a node to edit it. Connect ports by dragging from a bottom handle to a top handle.
      </Typography>
      {targetSchema && <TargetFields schema={targetSchema} target={target} onTarget={onTarget} info={report?.target} />}
    </Box>
  );
};

const parseDefault = (type, text) => {
  const t = String(text).trim();
  if (t === '') return { value: undefined };
  if (type === 'bool') {
    if (t === 'true' || t === 'false') return { value: t === 'true' };
    return { error: 'true or false' };
  }
  const n = Number(t);
  if (!Number.isFinite(n)) return { error: 'a number' };
  if (type === 'int' && !Number.isInteger(n)) return { error: 'a whole number' };
  return { value: n };
};

/** Parameters of a reusable subgraph: instances set them, expressions (`=name`) inside use them (d09 §4.2). */
const DefinitionParams = ({ name, definition, onChange }) => {
  const params = definition.params || [];
  const [errors, setErrors] = useState({});
  const update = (index, patch, rename = null) =>
    onChange(
      params.map((p, i) => (i === index ? { ...p, ...patch } : p)),
      rename,
    );
  const freeName = () => {
    const used = new Set(params.map((p) => p.name));
    for (let i = 1; ; i += 1) if (!used.has(`p${i}`)) return `p${i}`;
  };
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
          Parameters
        </Typography>
        <Button
          size="small"
          startIcon={<Add />}
          onClick={() => onChange([...params, { name: freeName(), type: 'int', default: 1 }])}
        >
          Add
        </Button>
      </Box>
      {params.length === 0 && (
        <Typography variant="caption" sx={{ color: 'text.secondary' }}>
          No parameters. Add one, then use it in a node field as an expression, for example <code>=width</code> or{' '}
          <code>=2*width</code>; each instance of {name} sets its own value.
        </Typography>
      )}
      {params.map((p, i) => {
        const others = new Set(params.filter((_, j) => j !== i).map((q) => q.name));
        return (
          <Box key={`${i}.${p.name}`} sx={{ border: 1, borderColor: 'divider', borderRadius: 1, p: 1, display: 'grid', gap: 1 }}>
            <Box sx={{ display: 'flex', gap: 1 }}>
              <DraftField
                label="Name"
                value={p.name}
                error={errors[`name.${i}`]}
                onCommit={(text) => {
                  const next = text.trim();
                  const problem = !IDENTIFIER.test(next)
                    ? 'lower-case letters, digits and _'
                    : others.has(next)
                      ? 'already used'
                      : null;
                  setErrors((e) => ({ ...e, [`name.${i}`]: problem }));
                  if (!problem) update(i, { name: next }, { from: p.name, to: next });
                }}
                sx={{ flex: 1 }}
              />
              <TextField
                select
                size="small"
                label="Type"
                value={p.type || 'int'}
                onChange={(e) => update(i, { type: e.target.value, default: undefined })}
                sx={{ width: 90 }}
              >
                {DEFINITION_PARAM_TYPES.map((t) => (
                  <MenuItem key={t} value={t}>
                    {t}
                  </MenuItem>
                ))}
              </TextField>
              <Tooltip title="Remove the parameter (instances drop their value)">
                <IconButton size="small" onClick={() => onChange(params.filter((_, j) => j !== i))}>
                  <DeleteOutline fontSize="small" />
                </IconButton>
              </Tooltip>
            </Box>
            <DraftField
              key={`default.${p.type}.${String(p.default)}`}
              label="Default"
              value={p.default === undefined ? '' : String(p.default)}
              error={errors[`default.${i}`]}
              helperText="Empty: every instance must set it"
              onCommit={(text) => {
                const parsed = parseDefault(p.type || 'int', text);
                setErrors((e) => ({ ...e, [`default.${i}`]: parsed.error ? `Expected ${parsed.error}` : null }));
                if (!parsed.error) update(i, { default: parsed.value });
              }}
            />
            <DraftField label="Description" value={p.doc || ''} onCommit={(text) => update(i, { doc: text.trim() })} />
          </Box>
        );
      })}
    </Box>
  );
};

const DefinitionSummary = ({ name, definition, onParams }) => (
  <Box sx={PANEL}>
    <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
      Subgraph {name}
    </Typography>
    <Typography variant="caption" sx={{ color: 'text.secondary' }}>
      {definition.inputs.length} input(s), {definition.nodes.length} node(s), {definition.outputs.length} output(s).
      Changes apply to every instance.
    </Typography>
    <Divider />
    <DefinitionParams name={name} definition={definition} onChange={onParams} />
  </Box>
);

const Inspector = ({ pkg, definition, selection, multiple = 0, catalog, report, handlers, openInstances, targetSchema, target, onTarget }) => {
  const taken = new Set([
    ...definition.nodes.map((n) => n.id),
    ...definition.inputs.map((p) => p.name),
    ...definition.outputs.map((p) => p.name),
  ]);
  if (multiple) {
    return (
      <Box sx={{ p: 1.5 }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
          {multiple} items selected
        </Typography>
        <Typography variant="body2" sx={{ color: 'text.secondary' }}>
          Use Group in the toolbar to move the selected nodes into a reusable subgraph, or Delete to remove them.
        </Typography>
      </Box>
    );
  }
  if (!selection) {
    const name = editingName(pkg);
    if (!definitionRole(pkg, name)) {
      return (
        <DefinitionSummary
          name={name}
          definition={definition}
          onParams={(params, rename) => handlers.setDefinitionParams(name, params, rename)}
        />
      );
    }
    return (
      <GraphSummary pkg={pkg} report={report} onRename={handlers.renameModel} targetSchema={targetSchema} target={target} onTarget={onTarget} />
    );
  }

  if (selection.startsWith(`${GRAPH_IN}:`)) {
    const name = selection.slice(GRAPH_IN.length + 1);
    const port = definition.inputs.find((p) => p.name === name);
    if (!port) return null;
    return (
      <InputInspector
        port={port}
        dtypes={catalog.dtypes}
        symbols={pkg.symbols}
        report={report}
        taken={taken}
        onRename={(n) => handlers.renamePort(GRAPH_IN, name, n)}
        onType={(t) => handlers.setInputType(name, t)}
        onSymbol={handlers.setSymbol}
        onDelete={() => handlers.remove([selection])}
      />
    );
  }
  if (selection.startsWith(`${GRAPH_OUT}:`)) {
    const name = selection.slice(GRAPH_OUT.length + 1);
    const port = definition.outputs.find((p) => p.name === name);
    if (!port) return null;
    return (
      <OutputInspector
        port={port}
        report={report}
        taken={taken}
        onRename={(n) => handlers.renamePort(GRAPH_OUT, name, n)}
        onDelete={() => handlers.remove([selection])}
      />
    );
  }
  const node = definition.nodes.find((n) => n.id === selection);
  if (!node) return null;
  const problems = (report?.diagnostics || []).filter((d) => d.node === node.id);
  return (
    <NodeInspector
      key={node.id}
      pkg={pkg}
      node={node}
      manifest={catalog.byId[node.op]}
      report={report}
      problems={problems}
      taken={taken}
      onParam={(name, value) => handlers.setParam(node.id, name, value)}
      onRename={(n) => handlers.renameNode(node.id, n)}
      onDelete={() => handlers.remove([node.id])}
      onOpen={() => handlers.openDefinition(node.op)}
      onExpand={() => handlers.expand(node.id)}
      peeking={Boolean(openInstances?.has(node.id))}
      onPeek={() => handlers.togglePeek(node.id)}
    />
  );
};

export default Inspector;

