// Whether the window is a phone's (under `sm`), for what CSS cannot adapt, such as the units of an SVG chart.
import { useMediaQuery, useTheme } from '@mui/material';

/** The widest a chart is drawn on a phone, in viewBox units: near its real width, so its 12 px labels stay readable. */
export const PHONE_CHART_WIDTH = 320;

export default function usePhone() {
  return useMediaQuery(useTheme().breakpoints.down('sm'));
}
