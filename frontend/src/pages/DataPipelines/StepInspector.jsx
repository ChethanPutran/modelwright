// The selected data step in the inspector pane (DataPipeline design): its settings (fields from GET
// /data-pipelines/steps), what it produced, and the diagnostics the last preview reported for it.
import { Box, Button, Typography } from '@mui/material';
import { Callout, InspectorPane } from '../../components/ui';
import SchemaFields from '../../components/ui/SchemaFields.jsx';
import { fieldLabelSx } from '../../components/ui/compactStyles';
import { formatAgo } from '../../utils/format';
import { categoryColor } from './categories';

export const STEP_INSPECTOR_WIDTH = 280;

const Row = ({ label, children, color }) => (
  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
    <Box component="span" sx={{ fontSize: 11, color: 'text.secondary' }}>{label}</Box>
    <Box component="span" sx={{ color }}>{children}</Box>
  </Box>
);

function Header({ node, spec }) {
  return (
    <>
      <Box sx={{ width: 8, height: 8, borderRadius: '2px', bgcolor: categoryColor(spec?.category), flexShrink: 0 }} />
      <Typography component="h2" sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }} noWrap>{node?.title || 'Step'}</Typography>
      <Box sx={{ flexGrow: 1 }} />
      {spec && <Typography sx={{ fontSize: 11, color: 'text.secondary', lineHeight: 'normal' }}>{spec.category.charAt(0).toUpperCase() + spec.category.slice(1)}</Typography>}
    </>
  );
}

export default function StepInspector({ node, spec, stats, diagnostics, onChange, optionsFor, renderField, framework, frameworks, onRemove }) {
  const label = (frameworks || []).find((f) => f.value === framework)?.label || framework;
  const onFramework = spec?.frameworks?.includes(framework);
  const num = (v) => (typeof v === 'number' ? v.toLocaleString() : '—');
  return (
    <InspectorPane width={STEP_INSPECTOR_WIDTH} header={<Header node={node} spec={spec} />}>
      {!node ? (
        <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>Select a step on the graph.</Typography>
      ) : (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', lineHeight: 'normal' }}>
          <SchemaFields variant="inspector" fields={spec?.fields} values={node.settings} optionsFor={optionsFor} renderField={renderField}
            onChange={(settings) => onChange({ ...node, settings })} />
          {spec?.category !== 'source' && framework && (
            <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>
              {onFramework ? `Runs on ${label}.` : 'Runs on the built-in engine (no implementation for the chosen framework).'}
            </Typography>
          )}
          <Box sx={{ borderTop: 1, borderColor: 'divider', pt: '12px', display: 'flex', flexDirection: 'column', gap: '6px', fontSize: 12 }}>
            <Box component="span" sx={fieldLabelSx}>Step output</Box>
            <Row label="Rows in">{num(stats?.rows_in)}</Row>
            <Row label="Rows out">{num(stats?.rows_out)}</Row>
            <Row label="Cached" color={stats?.cached_at ? 'success.main' : undefined}>
              {stats?.cached_at ? `● Yes, ${formatAgo(stats.cached_at)}` : 'No'}
            </Row>
          </Box>
          {onRemove && <Button size="small" color="error" variant="outlined" onClick={onRemove}>Remove step</Button>}
          {diagnostics.map((d) => (
            <Callout key={d.message} tone="warning" sx={{ borderRadius: '8px', lineHeight: 1.45 }}>{d.message}</Callout>
          ))}
        </Box>
      )}
    </InspectorPane>
  );
}
