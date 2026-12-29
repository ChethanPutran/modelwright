// "Notification settings": which kinds of notification the signed-in person receives (d21 Notifications, ISS-0291).
// The kinds, their groups, labels and descriptions come from GET /notification-settings; a switch saves at once.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, Switch, Typography } from '@mui/material';
import useApiData from '../../hooks/useApiData';
import { errorText } from '../../utils/plannedAction';
import { getNotificationSettings, saveNotificationSettings } from './api';

const byGroup = (kinds) => {
  const groups = [];
  kinds.forEach((k) => {
    const group = groups.find((g) => g.name === k.group) || groups[groups.push({ name: k.group, kinds: [] }) - 1];
    group.kinds.push(k);
  });
  return groups;
};

export default function NotificationSettingsDialog({ onClose, onChanged }) {
  const load = useCallback(() => getNotificationSettings(), []);
  const { data, error, loading } = useApiData(load);
  const [choices, setChoices] = useState({}); // kind -> enabled, shown at once and kept if the save works
  const [problem, setProblem] = useState(null);
  const kinds = (data?.kinds || []).map((k) => ({ ...k, enabled: choices[k.kind] ?? k.enabled }));

  const toggle = async (kind, enabled) => {
    setChoices((cur) => ({ ...cur, [kind]: enabled }));
    try {
      await saveNotificationSettings({ [kind]: enabled });
      setProblem(null);
      onChanged();
    } catch (err) {
      setChoices((cur) => { const { [kind]: _undone, ...rest } = cur; return rest; });
      setProblem(errorText(err));
    }
  };

  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth aria-labelledby="notification-settings-title">
      <DialogTitle id="notification-settings-title">Notification settings</DialogTitle>
      <DialogContent>
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            mb: 1
          }}>
          Choose what you are told about. This is your own setting; a kind you turn off is hidden, not deleted.
        </Typography>
        {loading && <LinearProgress />}
        {(error || problem) && <Alert severity="error" sx={{ mb: 1 }}>{error || problem}</Alert>}
        {byGroup(kinds).map((group) => (
          <Box key={group.name} sx={{ mt: 1.5 }}>
            <Typography
              variant="overline"
              component="div"
              sx={{
                color: "text.secondary",
                lineHeight: 'normal'
              }}>{group.name}</Typography>
            {group.kinds.map((k) => (
              <Box key={k.kind} sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 0.25 }}>
                <Box sx={{ flexGrow: 1, minWidth: 0 }}>
                  <Typography sx={{ fontSize: 13 }}>{k.label}</Typography>
                  <Typography variant="caption" sx={{
                    color: "text.secondary"
                  }}>{k.description}</Typography>
                </Box>
                <Switch size="small" checked={k.enabled} onChange={(e) => toggle(k.kind, e.target.checked)} slotProps={{ input: { 'aria-label': k.label } }} />
              </Box>
            ))}
          </Box>
        ))}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Done</Button>
      </DialogActions>
    </Dialog>
  );
}
