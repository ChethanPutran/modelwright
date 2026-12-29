// Handlers of a palette row that is added by dragging or double-clicking with a mouse. A finger can do neither on a
// draggable row, so there a single tap adds it.
let touched = false;

export const tapToAdd = (add) => ({
  onClick: (e) => {
    touched = e.nativeEvent.pointerType === 'touch';
    if (touched) add();
  },
  onDoubleClick: () => { if (!touched) add(); },
});
