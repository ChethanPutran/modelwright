// The hooks of @mention autocomplete: `useMentionable` loads the people once per group of boxes; `useMentionPicker`
// binds one text field (state, caret, keyboard) and returns what MentionMenu draws.
import { useEffect, useRef, useState } from 'react';
import { useApiData } from '../../hooks/useApiData';
import { getProjectId } from '../../services/project';
import { listMentionable } from './api';
import { activeMention, insertMention, matchMembers } from './mentions';

export function useMentionable() {
  const people = useApiData(() => listMentionable(), `mentionable:${getProjectId()}`);
  return people.data || [];
}

/** Handlers for one field (`value`/`setValue` are its state). Spread `bind` on the input; render `menu` beside it. */
export function useMentionPicker({ value, setValue, members }) {
  const inputRef = useRef(null);
  const [caret, setCaret] = useState(0);
  const [index, setIndex] = useState(0);
  const [closedAt, setClosedAt] = useState(-1);
  const pendingCaret = useRef(null); // where to put the caret once the inserted text is in the field

  const active = activeMention(value, caret);
  const options = active && active.start !== closedAt ? matchMembers(members, active.query) : [];
  const open = options.length > 0;
  const selected = Math.min(index, Math.max(options.length - 1, 0));

  useEffect(() => {
    if (pendingCaret.current === null) return;
    inputRef.current?.setSelectionRange(pendingCaret.current, pendingCaret.current);
    inputRef.current?.focus();
    pendingCaret.current = null;
  }, [value]);

  const pick = (member) => {
    const next = insertMention(value, caret, active.start, member.handle);
    setValue(next.text);
    setCaret(next.caret);
    pendingCaret.current = next.caret;
  };

  const bind = {
    inputRef,
    onChange: (e) => {
      setValue(e.target.value);
      setCaret(e.target.selectionStart ?? e.target.value.length);
      setIndex(0);
    },
    onSelect: (e) => setCaret(e.target.selectionStart ?? 0),
  };
  /** True when the key was used by the open list (the caller then skips its own handling, e.g. Enter to send). */
  const handleKey = (e) => {
    if (!open) return false;
    if (e.key === 'ArrowDown') setIndex((selected + 1) % options.length);
    else if (e.key === 'ArrowUp') setIndex((selected - 1 + options.length) % options.length);
    else if (e.key === 'Enter' || e.key === 'Tab') pick(options[selected]);
    else if (e.key === 'Escape') setClosedAt(active.start);
    else return false;
    e.preventDefault();
    return true;
  };
  return { bind, handleKey, menu: { options, selected, open, onPick: pick } };
}
