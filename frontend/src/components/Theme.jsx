import { createTheme } from '@mui/material/styles';
import { PEOPLE, accents, onStatus } from './accents.js';

// Modelwright design tokens: a macOS-style look (source-list sidebar, unified toolbar, hairlines, one accent).
// The UI redesign canvas ("Modelwright UI redesign") is the reference for every value here.
export const tokens = {
  light: {
    accent: accents.light.main,
    accentHover: accents.light.hover,
    text: '#1D1D1F',
    textSecondary: '#636366',
    textTertiary: '#6E6E73',
    window: '#FFFFFF',
    page: '#F5F5F7',
    sidebar: '#EEEEF0',
    inspector: '#FAFAFB',
    listPane: '#FCFCFD',
    listSelected: '#E3EEFF',
    subtle: '#F7F7F9',
    track: '#EEEEF0',
    note: '#F2F2F4',
    // The preferences window's toolbar: its bottom line, tab text and the chosen tab.
    barLine: '#E0E0E4',
    tabText: '#3A3A3C',
    tabOn: '#E3E3E7',
    gridline: '#F0F0F2',
    switchOn: '#34C759',
    tint: '#E8F1FF',
    orange: '#E07A00',
    // Home & build screens (palette.home): unread notification row, faint marks, hero and warning tints, icon tiles,
    // the selected and chosen card tints, the dialog scrim and strong body text.
    unreadTint: '#F5F9FF',
    // The green dot of the sidebar's status lines.
    statusDot: '#28A745',
    faint: '#AEAEB2',
    heroTint: '#F2F7FF',
    warnTint: '#FFF4E5',
    warnText: '#B25000',
    iconPurple: '#AF52DE',
    iconOrange: '#FF9500',
    homeSelectedTint: '#EEF5FF',
    choiceTint: '#F3F8FF',
    scrim: 'rgba(30,30,35,0.28)',
    textStrong: '#3A3A3C',
    rowLine: '#F3F3F5',
    hairline: '#E5E5EA',
    sidebarLine: '#DCDCE0',
    control: '#D2D2D7',
    // The designs' .btn: its fill and outline (dark mode raises it on a grey fill), and its hover fill.
    buttonFill: '#FFFFFF',
    buttonLine: '#D2D2D7',
    buttonHover: '#FAFAFB',
    // The designs' .seg: its track and the chosen segment.
    segTrack: '#EEEEF0',
    segOn: '#FFFFFF',
    frame: '#C7C8CD',
    accentTint: '#E3EEFF',
    // Data and training screens: a failure card's outline and a skipped step's mark, the purple PREVIEW tag fill,
    // and avatar fills of people in a list, in order (labelers, team members).
    errorRule: '#F3C2C2',
    skippedMark: '#C7C7CC',
    secondaryTint: '#F4ECF8',
    avatars: [PEOPLE.orange, PEOPLE.purple, PEOPLE.navy, PEOPLE.green],
    // Run screens: a finished step's dot and bar; the log view's paper, search hits (the current one stronger), the
    // current hit's row and a warning's row.
    doneMark: '#28A745',
    // Compare: a setting of the reference run that differs (removed), the value it has in another run (added), and the
    // part of the text that changed, as a code diff marks them.
    diffRemoved: '#FFE9E7',
    diffRemovedStrong: '#FFC2BC',
    diffAdded: '#E3F6E8',
    diffAddedStrong: '#B0E8BF',
    logPaper: '#FBFBFC',
    logHit: '#FFF3B0',
    logHitCurrent: '#FFD60A',
    logCurrentRow: '#FFFBE6',
    logWarnRow: '#FFF9F0',
    selectedRow: accents.light.fill,
    // Graph canvases (Model Studio): dotted background, edges, I/O nodes, form fields, soft row lines.
    canvas: '#F7F7F9',
    canvasDot: '#D1D1D6',
    edge: '#A1A1A6',
    ioNode: '#F2F2F4',
    field: '#C7C8CD',
    softLine: '#F0F0F2',
    lineNumber: '#AEAEB2',
    selectedTint: '#E8F1FF',
    customTint: '#FFF8EF',
    customBar: '#E07A00',
    noteBg: '#FFF4E5',
    noteText: '#8A3D00',
    skip: '#AF52DE',
    draftTint: '#F3F8FF',
    successTint: '#E6F4EA',
    diffDot: '#D9DADF',
    addedTint: '#F2F8F3',
    removedTint: '#FFF5F5',
    changedTint: '#F2F7FF',
    placeholder: '#6E6E73',
    // Ship screens: a Finder path selection and the rollout's current-stage tint.
    pathSelected: '#DCDCE0',
    chartOrangeTint: '#FFF7EE',
    // The assistant's drafts (Assistant design): purple mark, tag text, tints and the dashed draft lines.
    assistantMark: '#8E44AD',
    assistantText: '#6B2F87',
    assistantTint: '#F3EBFA',
    assistantBorder: '#E2D2F0',
    assistantLine: '#B9A3CC',
    acceptedTint: '#E9F6EC',
    presence: [PEOPLE.blue, PEOPLE.purple, PEOPLE.orange, PEOPLE.green, PEOPLE.red],
    heatRamp: ['#F5F9FF', '#DCEBFF', '#B3D3FF', '#7DB3FF', '#3D8BF0', '#0B5CC8'],
    // Status colours always come with a label or an icon, never alone.
    success: '#1E7B34',
    info: '#0058B8',
    warning: '#B25000',
    error: '#C41E1E',
  },
  dark: {
    accent: accents.dark.main,
    accentHover: accents.dark.hover,
    text: '#F5F5F7',
    textSecondary: '#98989D',
    textTertiary: '#8E8E93',
    window: '#1E1E1E',
    page: '#161617',
    sidebar: '#2A2A2C',
    inspector: '#232325',
    listPane: '#212123',
    listSelected: 'rgba(10, 132, 255, 0.22)',
    subtle: '#2A2A2C',
    track: '#3A3A3C',
    note: '#2C2C2E',
    barLine: '#3A3A3C',
    tabText: '#D1D1D6',
    tabOn: '#3A3A3C',
    gridline: '#2E2E30',
    switchOn: '#30D158',
    tint: 'rgba(100, 181, 255, 0.16)',
    orange: '#FF9F0A',
    unreadTint: '#14243A',
    statusDot: '#30D158',
    faint: '#636366',
    heroTint: '#1A2230',
    warnTint: '#3A2A12',
    warnText: '#FFB340',
    iconPurple: '#BF5AF2',
    iconOrange: '#FF9F0A',
    homeSelectedTint: '#14243A',
    choiceTint: '#14243A',
    scrim: 'rgba(0,0,0,0.45)',
    textStrong: '#D1D1D6',
    rowLine: '#2E2E30',
    hairline: '#3A3A3C',
    sidebarLine: '#3A3A3C',
    control: '#48484A',
    buttonFill: '#3A3A3C',
    buttonLine: '#545458',
    buttonHover: '#48484A',
    segTrack: '#2C2C2E',
    segOn: '#636366',
    frame: '#5A5A5E',
    accentTint: '#1A3A5C',
    errorRule: 'rgba(255, 69, 58, 0.4)',
    skippedMark: '#48484A',
    secondaryTint: 'rgba(191, 90, 242, 0.18)',
    avatars: [PEOPLE.orange, PEOPLE.purple, PEOPLE.navy, PEOPLE.green],
    doneMark: '#30D158',
    diffRemoved: 'rgba(255, 69, 58, 0.16)',
    diffRemovedStrong: 'rgba(255, 69, 58, 0.42)',
    diffAdded: 'rgba(48, 209, 88, 0.14)',
    diffAddedStrong: 'rgba(48, 209, 88, 0.4)',
    logPaper: '#1A1A1C',
    logHit: 'rgba(255, 214, 10, 0.28)',
    logHitCurrent: 'rgba(255, 214, 10, 0.6)',
    logCurrentRow: 'rgba(255, 214, 10, 0.1)',
    logWarnRow: 'rgba(255, 159, 10, 0.08)',
    selectedRow: accents.dark.fill,
    canvas: '#1A1A1C',
    canvasDot: '#3A3A3C',
    edge: '#6E6E73',
    ioNode: '#2A2A2C',
    field: '#48484A',
    softLine: '#2E2E30',
    lineNumber: '#636366',
    selectedTint: '#0A2A4D',
    customTint: '#33260F',
    customBar: '#FF9F0A',
    noteBg: '#3A2A10',
    noteText: '#FFB340',
    skip: '#BF5AF2',
    draftTint: '#0F2236',
    successTint: '#12301B',
    diffDot: '#3A3A3C',
    addedTint: '#12301B',
    removedTint: '#3A1414',
    changedTint: '#0A2A4D',
    placeholder: '#8E8E93',
    pathSelected: '#3A3A3C',
    chartOrangeTint: '#33240F',
    assistantMark: '#BF5AF2',
    assistantText: '#D7A6F2',
    assistantTint: '#2E2236',
    assistantBorder: '#4A3558',
    assistantLine: '#7E6A90',
    acceptedTint: '#12301B',
    presence: [PEOPLE.blue, PEOPLE.purple, PEOPLE.orange, PEOPLE.green, PEOPLE.red],
    heatRamp: ['#16202C', '#13304F', '#174777', '#1F63A6', '#2F80D8', '#64B5FF'],
    success: '#30D158',
    info: '#64B5FF',
    warning: '#FF9F0A',
    error: '#FF453A',
  },
};

// The designs' font stacks, unchanged, so text renders with the same font as the designs on every machine.
// Inter comes with the app (main.jsx), so text looks and measures the same on every system.
export const FONT_STACK = '"Inter Variable", system-ui, sans-serif';
export const MONO_STACK = 'ui-monospace, "SF Mono", Menlo, monospace';

// Phones; and screens used with a finger, where controls get larger targets than the designs' desktop sizes.
const PHONE = '@media (max-width: 599.95px)';
const TOUCH = '@media (pointer: coarse)';
// Text links and other low controls of a page; the components excluded here get their touch height below. :where() keeps
// the specificity at zero, so a component's own position wins.
const LOW_CONTROLS = ':where(main, aside) :where(a, button):where(:not(.MuiButton-root, .MuiListItemButton-root, .MuiMenuItem-root, .MuiToggleButton-root))';

const build = (mode) => {
  const t = tokens[mode];
  return createTheme({
    palette: {
      mode,
      // `fill` is the accent under white text (a chosen row, a filled button).
      primary: { main: t.accent, dark: t.accentHover, fill: accents[mode].fill, contrastText: '#FFFFFF' },
      secondary: { main: mode === 'light' ? '#8E44AD' : '#BF5AF2', contrastText: '#FFFFFF' },
      orange: { main: t.orange, contrastText: onStatus(mode) },
      success: { main: t.success, contrastText: onStatus(mode) },
      info: { main: t.info, contrastText: onStatus(mode) },
      warning: { main: t.warning, contrastText: onStatus(mode) },
      error: { main: t.error, contrastText: onStatus(mode) },
      text: { primary: t.text, secondary: t.textSecondary, tertiary: t.textTertiary },
      background: { default: t.page, paper: t.window, listPane: t.listPane, accentTint: t.accentTint, listSelected: t.listSelected, subtle: t.subtle, track: t.track, segTrack: t.segTrack, segOn: t.segOn, note: t.note, inspector: t.inspector, tint: t.tint, canvas: t.canvas,
        pathSelected: t.pathSelected, rowLine: t.rowLine, secondaryTint: t.secondaryTint },
      // Lines the designs draw besides the hairline divider: popover and window frames, control borders.
      line: { frame: t.frame, control: t.control, error: t.errorRule, skipped: t.skippedMark },
      windowBar: { line: t.barLine, tab: t.tabText, tabOn: t.tabOn },
      home: {
        unreadTint: t.unreadTint, faint: t.faint, heroTint: t.heroTint, warnTint: t.warnTint, warnText: t.warnText,
        iconPurple: t.iconPurple, iconOrange: t.iconOrange, selectedTint: t.homeSelectedTint, choiceTint: t.choiceTint, scrim: t.scrim, textStrong: t.textStrong, statusDot: t.statusDot,
      },
      divider: t.hairline,
      assistant: { mark: t.assistantMark, text: t.assistantText, tint: t.assistantTint, border: t.assistantBorder, line: t.assistantLine, accepted: t.acceptedTint },
      control: t.control,
      gridline: t.gridline,
      // The rollout's current-stage tint.
      chart: { orangeTint: t.chartOrangeTint },
      switchOn: t.switchOn,
      // Avatar fills of people in a list, in order; a log excerpt on a dark panel, in both appearances.
      avatars: t.avatars,
      run: { done: t.doneMark, diffRemoved: t.diffRemoved, diffRemovedStrong: t.diffRemovedStrong, diffAdded: t.diffAdded, diffAddedStrong: t.diffAddedStrong },
      log: { paper: t.logPaper, hit: t.logHit, hitCurrent: t.logHitCurrent, currentRow: t.logCurrentRow, warnRow: t.logWarnRow },
      terminal: { bg: '#1D1D1F', text: '#E5E5EA', lineNumber: '#8E8E93', warning: '#FFD60A', error: '#FFD5D2', errorRow: 'rgba(255,69,58,0.28)' },
      graph: {
        dot: t.canvasDot, edge: t.edge, ioNode: t.ioNode, field: t.field, softLine: t.softLine, control: t.control,
        lineNumber: t.lineNumber, selectedTint: t.selectedTint, customTint: t.customTint, customBar: t.customBar,
        noteBg: t.noteBg, noteText: t.noteText, skip: t.skip, draftTint: t.draftTint, successTint: t.successTint,
        diffDot: t.diffDot, addedTint: t.addedTint, removedTint: t.removedTint, changedTint: t.changedTint,
        heatRamp: t.heatRamp, presence: t.presence, placeholder: t.placeholder,
      },
    },
    typography: {
      fontFamily: FONT_STACK,
      fontSize: 13,
      htmlFontSize: 16,
      // Headings reach their design size at 1024 px and shrink a little below it.
      h1: { fontSize: 'clamp(1.375rem, 1.1rem + 1.1vw, 1.75rem)', fontWeight: 700 },
      h2: { fontSize: 'clamp(1.25rem, 1rem + 0.8vw, 1.5rem)', fontWeight: 700 },
      h3: { fontSize: 'clamp(1.1875rem, 1rem + 0.6vw, 1.375rem)', fontWeight: 700 },
      h4: { fontSize: '1.25rem', fontWeight: 700 },
      h5: { fontSize: '1.0625rem', fontWeight: 600 },
      h6: { fontSize: '0.9375rem', fontWeight: 600 },
      subtitle1: { fontSize: '0.875rem', fontWeight: 600 },
      subtitle2: { fontSize: '0.8125rem', fontWeight: 600 },
      body1: { fontSize: '0.8125rem' },
      body2: { fontSize: '0.75rem' },
      caption: { fontSize: '0.75rem', color: t.textSecondary },
      overline: { fontSize: '0.75rem', fontWeight: 600, letterSpacing: 0, textTransform: 'none' },
      button: { textTransform: 'none', fontWeight: 400, fontSize: 13 },
    },
    shape: { borderRadius: 8 },
    components: {
      MuiCssBaseline: {
        styleOverrides: {
          body: { WebkitFontSmoothing: 'antialiased', backgroundColor: t.page },
          code: { fontFamily: MONO_STACK },
          // A finger gets 6 px more above and below them, without moving anything.
          [TOUCH]: {
            [LOW_CONTROLS]: { position: 'relative' },
            [`${LOW_CONTROLS}::after`]: { content: "''", position: 'absolute', inset: '-6px 0' },
          },
        },
      },
      MuiButton: {
        defaultProps: { disableElevation: true },
        styleOverrides: {
          // The designs' .btn (outlined, text) and .pri (contained): 28 px high, 13 px type.
          root: { borderRadius: 6, height: 28, minHeight: 28, minWidth: 0, padding: '0 12px', fontSize: 13, fontWeight: 400, lineHeight: 'normal', whiteSpace: 'nowrap', [TOUCH]: { minHeight: '36px !important' } },
          contained: { fontWeight: 600, padding: '0 14px' },
          containedPrimary: { backgroundColor: accents[mode].fill, '&:hover': { backgroundColor: accents[mode].fillHover } },
          outlined: { borderColor: t.buttonLine, color: t.text, backgroundColor: t.buttonFill, '&:hover': { borderColor: t.buttonLine, backgroundColor: t.buttonHover } },
          // The designs draw one button size; small buttons are the same .btn / .pri.
          sizeSmall: { height: 28, minHeight: 28, padding: '0 12px', fontSize: 13 },
          containedSizeSmall: { padding: '0 14px' },
        },
      },
      MuiIconButton: { styleOverrides: { root: { borderRadius: 6, [TOUCH]: { minWidth: 36, minHeight: 36 } } } },
      MuiToggleButton: { styleOverrides: { root: { [TOUCH]: { minHeight: 32 } } } },
      MuiPaper: {
        defaultProps: { elevation: 0 },
        styleOverrides: { root: { backgroundImage: 'none' }, outlined: { borderColor: t.hairline } },
      },
      MuiCard: {
        defaultProps: { variant: 'outlined' },
        styleOverrides: { root: { borderRadius: 10, borderColor: t.hairline } },
      },
      MuiAppBar: {
        defaultProps: { elevation: 0, color: 'inherit' },
        styleOverrides: { root: { backgroundColor: t.window, color: t.text, borderBottom: `1px solid ${t.hairline}` } },
      },
      MuiDrawer: { styleOverrides: {
        // A drawer that opens over the page goes over the toolbar too, which would cover its first controls.
        root: { '&.MuiModal-root': { zIndex: 1300 } },
        paper: { backgroundColor: t.sidebar, borderRight: `1px solid ${t.sidebarLine}` },
      } },
      MuiTabs: { styleOverrides: { root: { minHeight: 36 }, indicator: { height: 2 } } },
      MuiTab: { styleOverrides: { root: { minHeight: 36, textTransform: 'none', fontSize: '0.8125rem', padding: '6px 12px' } } },
      MuiChip: { styleOverrides: {
        root: { borderRadius: 6, height: 22, fontSize: '0.75rem' },
        filledPrimary: { backgroundColor: accents[mode].fill, '&.MuiChip-clickable:hover': { backgroundColor: accents[mode].fillHover } },
      } },
      MuiTooltip: { styleOverrides: { tooltip: { fontSize: '0.75rem', borderRadius: 5 } } },
      MuiDialog: { styleOverrides: { paper: {
        borderRadius: 12, border: `1px solid ${t.hairline}`,
        [PHONE]: { margin: 16, maxWidth: 'calc(100% - 32px)', maxHeight: 'calc(100% - 32px)' },
      }, paperFullWidth: { [PHONE]: { width: 'calc(100% - 32px)' } } } },
      // On a phone a wide table scrolls sideways inside its card, not the page.
      MuiTable: { styleOverrides: { root: { [PHONE]: { display: 'block', overflowX: 'auto' } } } },
      MuiTableCell: {
        styleOverrides: {
          root: { borderBottomColor: t.rowLine, fontSize: '0.75rem', padding: '9px 16px', [PHONE]: { minWidth: 84 } },
          head: {
            color: t.textSecondary, fontWeight: 600, fontSize: '0.75rem', padding: '8px 16px',
            borderBottomColor: t.hairline,
          },
          sizeSmall: { padding: '9px 16px' },
        },
      },
      MuiOutlinedInput: {
        styleOverrides: {
          root: { borderRadius: 6, backgroundColor: t.window, '& .MuiOutlinedInput-notchedOutline': { borderColor: t.control } },
        },
      },
      MuiListItemButton: { styleOverrides: { root: { borderRadius: 6, [TOUCH]: { minHeight: 40 } } } },
    },
  });
};

export const lightTheme = build('light');
export const darkTheme = build('dark');
