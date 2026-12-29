// The Datasets screen's Statistics view: four cards (class balance, splits, quality checks, image sizes and lineage)
// of one dataset version. Opening a check's samples goes to the dataset explorer's Quality tab.
import { Alert, Box, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { MeterRow, Panel, cardHeadSx } from '../../components/ui';
import CheckList from '../../components/ui/CheckList';
import { producerInfo } from './producer';

const SPLIT_COLORS = ['primary.main', 'orange.main', 'secondary.main'];
const note = { fontSize: 11, lineHeight: 'normal', color: 'text.secondary' };
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const pct = (share) => `${Math.round(share * 100)}%`;

function Card({ title, gap = '10px', children }) {
  return <Panel variant="card" headerSx={cardHeadSx} title={title} sx={{ gap }}>{children}</Panel>;
}

function Figure({ label, value }) {
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', lineHeight: 'normal' }}>
      <Box component="span" sx={note}>{label}</Box>
      <Box component="span" sx={{ fontSize: 17, fontWeight: 700 }}>{value}</Box>
    </Box>
  );
}

export default function DatasetStatistics({ stats, quality, summary, onOpenCheck }) {
  if (!stats) return null;
  if (stats.state === 'computing') return <Alert severity="info">The statistics of this version are being computed.</Alert>;
  if (stats.state === 'failed') return <Alert severity="error">{stats.error || 'The statistics could not be computed.'}</Alert>;
  const largest = Math.max(1, ...stats.classes.map((c) => c.count));
  const splits = stats.splits?.items || [];
  const producer = summary?.produced_by;
  const episodes = summary?.modality === 'episodes'; // recorded episodes have neither classes nor splits
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'repeat(2, minmax(0, 1fr))' }, gap: '14px', alignContent: 'start' }}>
      {!episodes && <Card title="Class balance">
        {stats.classes.length ? stats.classes.map((c) => (
          <MeterRow key={c.name} look="balance" labelWidth={130} label={c.name} value={c.count / largest} text={c.count.toLocaleString('en-US')} />
        )) : <Box component="span" sx={note}>No labels: this data is unlabelled.</Box>}
        {stats.warnings.map((w) => (
          <Box key={w} component="span" sx={{ ...note, color: 'warning.main' }}>{`! ${w}`}</Box>
        ))}
      </Card>}
      {!episodes && <Card title="Splits" gap="12px">
        {splits.length ? (
          <>
            <Box sx={{ display: 'flex', height: 22, borderRadius: '5px', overflow: 'hidden', gap: '2px' }} role="img"
                 aria-label={splits.map((s) => `${s.name} ${pct(s.share)}`).join(', ')}>
              {splits.map((s, i) => <Box key={s.name} component="span" sx={{ flex: s.share, bgcolor: SPLIT_COLORS[i % SPLIT_COLORS.length] }} />)}
            </Box>
            <Box sx={{ display: 'flex', gap: '18px', flexWrap: 'wrap', fontSize: 12, lineHeight: 'normal' }}>
              {splits.map((s) => <span key={s.name}>{`${capital(s.name)} ${s.count.toLocaleString('en-US')} (${pct(s.share)})`}</span>)}
            </Box>
            {stats.splits.strategy && <Box component="span" sx={note}>{stats.splits.strategy}</Box>}
          </>
        ) : <Box component="span" sx={note}>No splits yet: a data pipeline's Split step makes them.</Box>}
      </Card>}
      <Card title="Quality checks">
        {quality?.length ? (
          <CheckList
            look="line"
            items={quality.map((c) => ({
              id: c.id, status: c.status, title: c.summary,
              action: c.has_items ? (c.status === 'failed' ? 'Show' : 'Review') : null,
            }))}
            onOpen={onOpenCheck}
          />
        ) : <Box component="span" sx={note}>No checks yet.</Box>}
        {episodes && stats.warnings.map((w) => <Box key={w} component="span" sx={{ ...note, color: 'warning.main' }}>{`! ${w}`}</Box>)}
      </Card>
      <Card title={stats.image ? 'Image sizes' : 'Lineage'}>
        {stats.image && (
          <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '10px', fontSize: 12 }}>
            <Figure label="Median" value={`${stats.image.median_width} × ${stats.image.median_height}`} />
            <Figure label="Smallest" value={`${stats.image.min_width} × ${stats.image.min_height}`} />
            <Figure label="Channels" value={stats.image.channels} />
          </Box>
        )}
        <Box component="span" sx={note}>
          {`Lineage: ${producer ? `${producerInfo(producer).verb} ${producer.pipeline_name}` : 'nothing (uploaded)'}`}
          {summary?.used_by_runs != null && ` · used by ${summary.used_by_runs} run${summary.used_by_runs === 1 ? '' : 's'}`}
          {' · '}
          <Link component={RouterLink} to="/artifacts" underline="none" sx={{ color: 'primary.dark' }}>See in Artifacts</Link>
        </Box>
      </Card>
    </Box>
  );
}
