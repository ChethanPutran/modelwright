// Statistics of a dataset version: class balance, quality checks, histograms and the version history.
import { Alert, Box, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { Panel, cardHeadSx } from '../../../components/ui';
import CheckList from '../../../components/ui/CheckList';
import DistributionBars from '../../../components/ui/DistributionBars';
import ProfilePanels from '../ProfilePanels';
import VersionStrip from './VersionStrip';
import { checkRows } from './quality';

const num = (v) => Number(v).toLocaleString();
const lab = { fontSize: 12, color: 'text.secondary' };
const note = (text) => <Box component="span" sx={lab}>{text}</Box>;

export default function StatisticsTab({ stats, quality, profile, profileLoading, profileError, datasetId, onTargetChange, versions, version, diff, unit, classNoun = 'class' }) {
  if (!stats) return null;
  if (stats.state === 'computing') return <Alert severity="info">The statistics of this version are being computed.</Alert>;
  if (stats.state === 'failed') return <Alert severity="error">{stats.error || 'The statistics could not be computed.'}</Alert>;
  const episodes = unit === 'episodes'; // no classes and no data pipeline: returns and lengths instead
  return (
    <>
      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: episodes ? 'minmax(0, 1fr)' : 'minmax(0, 1.2fr) minmax(0, 1fr)' } }}>
        {!episodes && <Panel variant="card" headerSx={cardHeadSx} title="Class balance" actions={note(`${unit} per ${classNoun}`)}>
          {stats.classes.length ? (
            <DistributionBars
              look="design"
              labelled
              bars={stats.classes.map((c) => ({ key: c.name, label: c.short_label || c.name, value: c.count, tip: `${c.name}: ${num(c.count)} ${unit} (${(c.share * 100).toFixed(1)}%)` }))}
              ariaLabel={`${unit} per ${classNoun}: ${stats.classes.map((c) => `${c.name} ${num(c.count)}`).join(', ')}`}
            />
          ) : note('No labels: this data is unlabelled.')}
          {note([stats.imbalance_ratio ? `Imbalance ratio ${stats.imbalance_ratio} : 1` : null, stats.balance_note, ...stats.warnings].filter(Boolean).join(' · '))}
        </Panel>}
        <Panel variant="card" headerSx={cardHeadSx} title="Quality checks">
          {quality?.length ? <CheckList look="design" items={checkRows(quality)} /> : note('No checks yet.')}
          {episodes && stats.warnings.length > 0 && note(stats.warnings.join(' · '))}
        </Panel>
      </Box>
      {stats.histograms.length > 0 && (
        <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'repeat(2, minmax(0, 1fr))' } }}>
          {stats.histograms.map((h) => {
            const first = h.bins[0];
            const last = h.bins[h.bins.length - 1];
            return (
              <Panel variant="card" headerSx={cardHeadSx} key={h.id} title={h.title} actions={note(h.note)}>
                <DistributionBars
                  look="design"
                  height={130}
                  bars={h.bins.map((b) => ({ key: b.lo, value: b.count, tip: `${num(b.lo)}–${num(b.hi)}${h.unit ? ` ${h.unit}` : ''}: ${num(b.count)} ${unit}` }))}
                  range={first ? [num(first.lo), num(last.hi)] : null}
                  ariaLabel={`${h.title} histogram`}
                />
              </Panel>
            );
          })}
        </Box>
      )}
      <ProfilePanels profile={profile} loading={profileLoading} error={profileError} datasetId={datasetId} version={version} onTargetChange={onTargetChange} />
      {versions?.length > 0 && (
        <Panel
          variant="card"
          headerSx={cardHeadSx}
          title="Versions"
          actions={!episodes && <Link component={RouterLink} to="/dashboard?tab=builder" underline="none" sx={{ fontSize: 12, color: 'primary.dark' }}>Open data pipeline</Link>}
        >
          <VersionStrip versions={versions} selected={version} diff={diff} unit={episodes ? unit : 'rows'} look="design" />
        </Panel>
      )}
    </>
  );
}
