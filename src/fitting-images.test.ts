import { describe, expect, test } from "bun:test";
import * as ai from "@earendil-works/pi-ai";
import type { Message } from "@earendil-works/pi-ai";
import { compactFittingPrefix } from "./fitting-prefix";
import { serializeMessagesToCompactRequest } from "./serializer";
import type { NativeCompactionRequestBody } from "./serializer";

// Pi's live request path drops the oldest images to fit its request-byte budget (pi-ai
// fitRequestImages). Provider usage, which compactFittingPrefix trusts for the measured prefix,
// counted that fitted request. A real session re-sent all 418 images in its compaction request
// (92 MB against 12.6 MB live); the provider rejected both the full and the prefix attempt, and the
// compaction was refused. The compaction request must carry the images Pi's own request carries.
const fitRequestImages = (ai as Record<string, unknown>).fitRequestImages as
	| ((payload: unknown, model: unknown, context: { messages: Message[] }, budget?: number) => { imagesOmitted: number })
	| undefined;

const model = {
	id: "gpt-6.3-astra", name: "astra", provider: "cliproxyapi", api: "openai-responses", baseUrl: "http://proxy.invalid/v1",
	reasoning: true, input: ["text", "image"], contextWindow: 1_050_000, maxTokens: 128_000,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
} as never as NonNullable<Parameters<typeof compactFittingPrefix>[0]["model"]>;

const usage = (input: number) => ({ input, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: input + 10,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } });

function screenshotSession(images: number): Message[] {
	const messages: Message[] = [{ role: "user", content: "look at the screens", timestamp: 1 } as Message];
	for (let i = 0; i < images; i++) {
		const id = `call_${i}|fc_${i}`;
		messages.push({ role: "assistant", provider: model.provider, api: model.api, model: model.id, stopReason: "toolUse",
			content: [{ type: "toolCall", id, name: "read", arguments: { path: `/s/${i}.png` } }],
			usage: usage(10_000 + i * 200), timestamp: 2 + i } as unknown as Message);
		// ~400 KB of base64 per screenshot: 40 of them exceed Pi's 12 MiB request image budget.
		messages.push({ role: "toolResult", toolCallId: id, toolName: "read", isError: false, timestamp: 2 + i,
			content: [{ type: "image", mimeType: "image/png", data: (String.fromCharCode(65 + (i % 26)) + "A").repeat(200_000) }] } as Message);
	}
	messages.push({ role: "assistant", provider: model.provider, api: model.api, model: model.id, stopReason: "stop",
		content: [{ type: "text", text: "done" }], usage: usage(20_000), timestamp: 100 } as unknown as Message);
	return messages;
}

describe("compaction request images", () => {
	test.skipIf(!fitRequestImages)("sends only the images Pi's own fitted request carried", async () => {
		const messages = screenshotSession(40);
		const starts = new Map<number, Message>();
		const request = serializeMessagesToCompactRequest({ model: model as never, messages: messages as never, instructions: "", messageStarts: starts });
		const live = fitRequestImages!({ model: model.id, input: request.input, stream: true, store: false }, model, { messages });
		expect(live.imagesOmitted).toBeGreaterThan(0);

		const sent: NativeCompactionRequestBody[] = [];
		const fitted = await compactFittingPrefix({
			ctx: {} as never, model, request, starts, limit: 922_000, maxItemTokens: 32_768, tokensBefore: 20_010, forcePrefix: false,
			execute: async (body) => {
				sent.push(body);
				return { ok: true, compactionItem: { type: "compaction", encrypted_content: "opaque" } };
			},
		});
		expect(fitted.ok).toBe(true);
		expect(sent).toHaveLength(1);
		const images = JSON.stringify(sent[0]).match(/data:image\//g)?.length ?? 0;
		expect(images).toBe(40 - live.imagesOmitted);
		expect(JSON.stringify(sent[0]).length).toBeLessThanOrEqual(12 * 1024 * 1024);
		// Only the provider request is fitted; the request object and its kept tail are untouched.
		expect(JSON.stringify(request.input).match(/data:image\//g)?.length).toBe(40);
	});
});
