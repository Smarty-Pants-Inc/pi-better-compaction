import { MASK_MESSAGES_EVENT, type MaskMessagesEvent } from "../src/credential-guard";

type Listener = (data: unknown) => void;

/**
 * A stand-in for pi.events. With a mask function it behaves like a masking extension that
 * answers the credential-guard event synchronously; without one it has no listener.
 */
export function testEvents(mask?: (messages: unknown[]) => unknown[]) {
	const listeners = new Map<string, Listener[]>();
	if (mask) {
		listeners.set(MASK_MESSAGES_EVENT, [
			(data) => {
				const request = data as MaskMessagesEvent;
				request.result = mask(request.messages) as MaskMessagesEvent["result"];
			},
		]);
	}
	return {
		emitted: [] as Array<{ channel: string; data: unknown }>,
		emit(channel: string, data: unknown) {
			this.emitted.push({ channel, data });
			for (const listener of listeners.get(channel) ?? []) listener(data);
		},
		on(channel: string, listener: Listener) {
			listeners.set(channel, [...(listeners.get(channel) ?? []), listener]);
			return () => {};
		},
	};
}

/** Masks nothing: returns clones, as a guard with nothing to hide does. */
export const cloneMessages = (messages: unknown[]): unknown[] => messages.map((message) => structuredClone(message));

/** An emit for a stand-in pi.events that answers the masking event with `mask` and ignores the rest. */
export function maskingEmit(mask: (messages: unknown[]) => unknown[] = cloneMessages) {
	return (channel: string, data: unknown) => {
		if (channel !== MASK_MESSAGES_EVENT) return;
		const request = data as MaskMessagesEvent;
		request.result = mask(request.messages) as MaskMessagesEvent["result"];
	};
}
