// Message handling of the assistant chat, shared by Model Studio's Assistant panel and the Pipeline Canvas: the
// message shown while a reply is pending, dropping it again when the reply fails (the backend stores nothing then),
// replacing a proposal after a decision, and the follow-up chips of the latest reply.

let localCount = 0;

/** The user's message as shown until the reply arrives (the backend stores both together). */
export function pendingUserMessage(text) {
  localCount += 1;
  return { id: `local-${localCount}`, role: 'user', text, proposals: [], based_on: [], suggestions: [], pending: true };
}

/** The messages without one (a pending message whose reply failed), and without a half-written streamed reply. */
export const withoutMessage = (messages, id) => messages.filter((m) => m.id !== id && !m.streaming);

/** The reply as streamed so far: one assistant message at the end, replaced by the stored reply when it arrives. */
export const withStreamedText = (messages, text) => {
  const rest = messages.filter((m) => !m.streaming);
  return [...rest, { id: 'streaming', role: 'assistant', text, streaming: true, proposals: [], based_on: [], suggestions: [] }];
};

/** What the assistant says while writing a reply: the streamed text so far, or null before the first piece. */
export const streamingText = (messages) => messages.find((m) => m.streaming)?.text ?? null;

/** The pending message replaced by the stored conversation's view of it: the reply follows the user's text. */
export const withReply = (messages, pendingId, reply) => [
  ...messages.filter((m) => !m.streaming).map((m) => (m.id === pendingId ? { ...m, pending: false } : m)),
  reply,
];

/** Every copy of a proposal replaced by its saved version (after PATCH .../proposals/{id}). */
export const withProposal = (messages, proposal) => messages.map((m) => (
  (m.proposals || []).some((p) => p.id === proposal.id)
    ? { ...m, proposals: m.proposals.map((p) => (p.id === proposal.id ? proposal : p)) }
    : m
));

/** The follow-up chips of the latest assistant reply. */
export const latestSuggestions = (messages) => [...messages].reverse().find((m) => m.role === 'assistant')?.suggestions || [];
