// API & SDK (d21 "ApiSdk"): drive the current project from the Python SDK, the CLI or plain HTTP. Connection details,
// clients and snippets all come from GET /sdk.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, Link, Typography } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { Callout, PageHeading, Panel, designPageSx } from '../../components/ui';
import CodeBlock from '../../components/ui/CodeBlock';
import CopyField from '../../components/ui/CopyField';
import SegmentedControl from '../../components/ui/SegmentedControl';
import WorkspaceSettingsPane from '../../components/WorkspaceSettingsPane';
import { useApiData } from '../../hooks/useApiData';
import { getSdkInfo } from './api';

const versionLine = (c) => [c.package && `${c.package}${c.version ? ` ${c.version}` : ''}`, c.install].filter(Boolean).join(' · ');

export default function ApiSdk() {
  const { data: info, error, loading } = useApiData(getSdkInfo);
  const [tab, setTab] = useState(null);

  if (loading) return <><WorkspaceSettingsPane active="sdk" /><LinearProgress /></>;
  if (error) return <><WorkspaceSettingsPane active="sdk" /><Alert severity="error">Could not load the API details: {error}</Alert></>;

  const clients = info.clients || [];
  const client = clients.find((c) => c.id === tab) || clients[0];
  // Under the SDK's steps, the same steps from the CLI (when the CLI is not the open tab).
  const cli = client?.id !== 'cli' ? clients.find((c) => c.id === 'cli' && c.snippets.length) : null;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0, ...designPageSx(16, 20) }}>
      <WorkspaceSettingsPane active="sdk" />
      <PageHeading title="API and SDK" subtitle="Drive this project from Python, the terminal or plain HTTP">
        {clients.length > 1 && (
          <SegmentedControl variant="pill" ariaLabel="Client" options={clients} value={client?.id} onChange={setTab} />
        )}
        <Button variant="outlined" href={info.docs_url || undefined} target="_blank" rel="noreferrer" disabled={!info.docs_url}>
          OpenAPI Docs
        </Button>
      </PageHeading>

      <Box sx={{ display: 'grid', gap: '10px', gridTemplateColumns: { xs: '1fr', md: 'repeat(2, minmax(0, 1fr))' } }}>
        <CopyField label="Project id" value={info.project_id} labelWidth={72} />
        <CopyField label="Base URL" value={info.base_url} labelWidth={72} />
      </Box>

      <Callout tone="info" sx={{ p: '9px 12px' }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <span>You need an API token to log in. Tokens are created and revoked in</span>
          <Link component={RouterLink} to="/team" underline="always" sx={{
            color: "primary.dark"
          }}>Team › API tokens</Link>
          <span>.</span>
          {!info.docs_url && <span>Interactive docs are off on this server; the schema is at</span>}
          {!info.docs_url && <Link href={info.openapi_url} target="_blank" rel="noreferrer">openapi.json</Link>}
        </Box>
      </Callout>

      {client && (
        <>
          <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', md: 'repeat(2, minmax(0, 1fr))' } }}>
            {client.snippets.map((s, i) => (
              <CodeBlock key={s.title} look="design" step={i + 1} title={s.title} code={s.code} />
            ))}
          </Box>
          {client.snippets.length === 0 && (
            <Typography variant="body2" sx={{
              color: "text.secondary"
            }}>No examples for this client yet.</Typography>
          )}
        </>
      )}

      {cli && cli.snippets.map((s) => (
        <Panel
          key={s.title}
          variant="card"
          title={s.title}
          actions={<Typography sx={{ fontSize: 12, color: 'text.secondary' }}>{versionLine(cli)}</Typography>}
          sx={{ gap: '8px' }}
        >
          <CodeBlock look="design" code={s.code} />
        </Panel>
      ))}
    </Box>
  );
}
