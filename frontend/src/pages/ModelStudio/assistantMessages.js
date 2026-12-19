// Message handling of the assistant chat, shared by Model Studio's Assistant panel and the Pipeline Canvas: the
// message shown while a reply is pending, dropping it again when the reply fails (the backend stores nothing then),
// replacing a proposal after a decision, and the follow-up chips of the latest reply.

let localCount = 0;

/** The user's message as shown until the reply arrives (the backend stores both together). */
export function pendingUserMessage(text) {
  localCount += 1;
  return { id: `local-${localCount}`, role: 'user', text, proposals: [], based_on: [], suggestions: [], pending: true };
}

/** The messages without one (a pending message whose reply failed). */
export const withoutMessage = (messages, id) => messages.filter((m) => m.id !== id);

/** The pending message replaced by the stored conversation's view of it: the reply follows the user's text. */
export const withReply = (messages, pendingId, reply) => [
  ...messages.map((m) => (m.id === pendingId ? { ...m, pending: false } : m)),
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
