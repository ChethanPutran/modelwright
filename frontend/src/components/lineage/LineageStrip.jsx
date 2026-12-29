// The lineage strip of an object's page: data, model graph, run, model, deployment, always in that order, with links to
// the objects this one is connected to (GET /pipelines/lineage/strip). The object itself is marked and is not a link.
// Name one object: `uri` (a dataset or model), `executionId` or `deploymentId`. `label` is what the page calls the
// object, `version` changes when the strip should be read again (a run's status).
import { Box, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import useApiData from '../../hooks/useApiData';
import { apiService } from '../../services/api';
import { fullLineagePath, stripLink } from './stripLinks';

const quiet = { fontSize: 12, color: 'text.secondary', lineHeight: 1.4 };
const cut = { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', minWidth: 0 };

function Item({ kind, item, label }) {
  const to = stripLink(kind, item);
  const name = (item.current && label) || item.label;
  return (
    <Box component="li" title={[name, item.detail].filter(Boolean).join(', ')} sx={{ display: 'flex', alignItems: 'baseline', gap: '6px', minWidth: 0, fontSize: 13, lineHeight: 1.5 }}>
      {to
        ? <Link component={RouterLink} to={to} underline="hover" sx={{ color: 'primary.dark', ...cut }}>{name}</Link>
        : <Box component="span" aria-current={item.current ? 'true' : undefined} sx={{ fontWeight: item.current ? 600 : 400, ...cut }}>{name}</Box>}
      {item.detail && <Box component="span" sx={{ ...quiet, ...cut, flexShrink: 3 }}>{item.detail}</Box>}
    </Box>
  );
}

export default function LineageStrip({ uri, executionId, deploymentId, label, version = '' }) {
  const params = executionId ? { execution_id: executionId } : deploymentId ? { deployment_id: deploymentId } : uri ? { uri } : null;
  const strip = useApiData(() => apiService.getLineageStrip(params), params ? `strip|${JSON.stringify(params)}|${version}` : null);
  if (strip.error) return <Box sx={quiet}>{`Could not load the lineage: ${strip.error}`}</Box>;
  const stages = strip.data?.stages || [];
  if (stages.length < 2) return null; // nothing is connected to it yet
  const full = fullLineagePath(stages);
  return (
    <Box
      component="nav"
      aria-label="Lineage"
      sx={{ display: 'flex', flexDirection: { xs: 'column', sm: 'row' }, border: 1, borderColor: 'divider', borderRadius: '8px', overflow: 'hidden', bgcolor: 'background.paper', minWidth: 0 }}
    >
      {stages.map((stage, i) => {
        const here = stage.items.some((item) => item.current);
        return (
          <Box
            key={stage.kind}
            sx={{
              flex: '1 1 0', minWidth: 0, p: '8px 12px', borderColor: 'divider',
              ...(i > 0 && { borderLeft: { xs: 0, sm: 1 }, borderTop: { xs: 1, sm: 0 }, borderLeftColor: { sm: 'divider' }, borderTopColor: { xs: 'divider' } }),
              ...(here && { bgcolor: 'action.hover' }),
            }}
          >
            <Box sx={quiet}>{stage.label}</Box>
            <Box component="ul" sx={{ listStyle: 'none', m: 0, p: 0 }}>
              {stage.items.map((item) => <Item key={item.id ? `${item.id}:${item.version}` : item.uri || item.label} kind={stage.kind} item={item} label={label} />)}
              {stage.more > 0 && (
                <Box component="li" sx={quiet}>
                  {full ? <Link component={RouterLink} to={full} underline="hover" color="inherit">{`and ${stage.more} more`}</Link> : `and ${stage.more} more`}
                </Box>
              )}
            </Box>
          </Box>
        );
      })}
    </Box>
  );
}
