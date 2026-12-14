import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/**
 * Test fixture: a masking extension, loaded into a real Pi beside this package. It replaces
 * every SECRET-... value with [withheld] in the model's view of each request (Pi's context
 * event) and answers the masking event with masked clones, as a credential guard does.
 */
const SECRET = /SECRET-[A-Za-z0-9]{24}/g;
const mask = <T>(value: T): T => JSON.parse(JSON.stringify(value).replace(SECRET, "[withheld]")) as T;

export default function maskGuard(pi: ExtensionAPI) {
	pi.events.on("credential-guard:mask:1", (data) => {
		const request = data as { v?: unknown; messages?: unknown; result?: unknown };
		if (request?.v !== 1 || !Array.isArray(request.messages) || request.result !== null) return;
		request.result = mask(request.messages);
	});
	pi.on("context", (event) => ({ messages: mask(event.messages) }));
}
