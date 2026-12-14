import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/**
 * Channel on pi.events for the masking hook. Before pi-better-compaction sends messages to a
 * model provider for compaction, it emits this event with
 * `{ v: 1, sessionId, messages, result: null }`. A listener masks the messages synchronously
 * and sets `result` to an array of masked clones, one per message and in the same order.
 * The package never sends the original messages: when `result` is still null after the emit
 * (no listener, or one that does not answer), it declines to compact and Pi runs its own
 * compaction.
 */
export const MASK_MESSAGES_EVENT = "smarty:credential-guard:mask:v1";

export type MaskMessagesEvent = {
	v: 1;
	sessionId: string | undefined;
	messages: AgentMessage[];
	result: AgentMessage[] | null;
};

/** Returns masked clones of the messages, or undefined when no masking hook answered. */
export type MessageMasker = (messages: readonly AgentMessage[]) => AgentMessage[] | undefined;

function isValidResult(result: unknown, messages: readonly AgentMessage[]): result is AgentMessage[] {
	return (
		Array.isArray(result) &&
		result.length === messages.length &&
		result.every((message, index) => {
			const original = messages[index] as { role?: unknown };
			return typeof message === "object" && message !== null && (message as { role?: unknown }).role === original?.role;
		})
	);
}

/**
 * Ask the masking hook for masked clones of `messages`. Fails closed: any problem (no event
 * bus, a throwing listener, no answer, an answer of the wrong shape) yields undefined, and the
 * caller must not send the original messages anywhere.
 */
export function requestMaskedMessages(
	pi: Pick<ExtensionAPI, "events"> | undefined,
	sessionId: string | undefined,
	messages: readonly AgentMessage[],
): AgentMessage[] | undefined {
	const events = pi?.events;
	if (!events || typeof events.emit !== "function") return undefined;
	const request: MaskMessagesEvent = { v: 1, sessionId, messages: [...messages], result: null };
	try {
		events.emit(MASK_MESSAGES_EVENT, request);
	} catch {
		return undefined;
	}
	const result = request.result;
	return isValidResult(result, messages) ? result : undefined;
}
