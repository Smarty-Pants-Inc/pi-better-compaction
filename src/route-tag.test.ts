/**
 * Managed Anthropic route identity (cold restart keeps the signed block),
 * downgrade-safe replay, replay decision records, raw message ids and cold tool
 * declarations. Self-contained on purpose: it imports only modules that also
 * exist before this change, so each case reports RED or GREEN on its own there.
 */
import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createHmac } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ANTHROPIC_COMPACTION_BETA, clearAnthropicTools, executeAnthropicCompaction } from "./anthropic-compaction";
import { registerExtensionRuntime } from "./extension-runtime";
import { ANTHROPIC_COMPACTION_STRATEGY, DEFAULT_EXTENSION_CONFIG, createNativeCompactionDetails } from "./types";
import { COMPACTION_SUMMARY_PREFIX as PI_PREFIX, COMPACTION_SUMMARY_SUFFIX as PI_SUFFIX } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/messages.js";

const PREFIX = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
const SUFFIX = "\n</summary>";
const DECISION = "pi-better-compaction.anthropic-replay-decision";
const TOOLS_ENTRY = "pi-better-compaction.anthropic-tools";
const KEY = "route-key-for-tests-only";

// ── Reference route tag, computed independently of pbc ──────────────────
function canonical(url: string): string {
	const u = new URL(url);
	return `${u.protocol}//${u.host.toLowerCase()}${u.pathname.replace(/\/+$/, "")}`;
}
function tagFor(upstream: string, headers: Record<string, string> | null = null, key = KEY): string {
	const pairs = headers ? Object.keys(headers).sort().map((name) => [name, headers[name]]) : null;
	const material = JSON.stringify(["paperclip-pi-route/v1", "anthropic", "messages", canonical(upstream), "bearer", pairs]);
	return `pbc-route/v1/${createHmac("sha256", key).update(material).digest("hex")}`;
}
const UPSTREAM_A = "https://gateway-a.example.net";
const UPSTREAM_B = "https://gateway-b.example.net";
const TAG_A = tagFor(UPSTREAM_A);
const TAG_B = tagFor(UPSTREAM_B);

function claude(broker: string) {
	return { provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5-5", baseUrl: broker, input: ["text"], reasoning: true };
}
function bindingFor(broker: string, tag: string, model = "claude-opus-5-5") {
	return { v: 1, provider: "anthropic", api: "anthropic-messages", model, broker, tag };
}

// ── Managed marker: the launcher's route mask beside Pi's agent files ───
const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
const managedDir = mkdtempSync(join(tmpdir(), "pbc-route-managed-"));
const unmanagedDir = mkdtempSync(join(tmpdir(), "pbc-route-unmanaged-"));
writeFileSync(join(managedDir, "route-mask.json"), JSON.stringify({ forms: [] }));
function launchKind(managed: boolean) {
	process.env.PI_CODING_AGENT_DIR = managed ? managedDir : unmanagedDir;
}
afterAll(() => {
	if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
});

// ── Fake Anthropic gateway (summary requests) ───────────────────────────
// In-process: pbc's response capture calls the global fetch, which this file
// owns while its tests run (other files replace it with their own mocks).
type GatewayReply = { id: string; block: Record<string, unknown> };
const gateway = {
	url: "http://gateway.test",
	bodies: [] as Array<Record<string, any>>,
	replies: [] as GatewayReply[],
};
function sse(events: unknown[]): string {
	return events.map((event) => `event: x\ndata: ${JSON.stringify(event)}\n\n`).join("");
}
async function gatewayFetch(_input: unknown, init?: RequestInit): Promise<Response> {
	gateway.bodies.push(JSON.parse(String(init?.body)) as Record<string, any>);
	const reply = gateway.replies.shift() ?? { id: `msg_${gateway.bodies.length}`, block: block(`summary ${gateway.bodies.length}`) };
	return new Response(sse([
		{ type: "message_start", message: { id: reply.id, content: [] } },
		{ type: "content_block_start", index: 0, content_block: reply.block },
		{ type: "content_block_stop", index: 0 },
		{ type: "message_delta", delta: { stop_reason: "compaction" } },
		{ type: "message_stop" },
	]), { headers: { "content-type": "text/event-stream" } });
}
let otherFetch: typeof fetch;
beforeEach(() => {
	otherFetch = globalThis.fetch;
	globalThis.fetch = gatewayFetch as typeof fetch;
});

function block(content: string, signature = `sig-${content.length}-${content.charCodeAt(content.length - 1)}`) {
	return { type: "compaction", content, signature };
}

/** What pi-ai's Anthropic serializer sends for the summary request (shape only). */
function piLikePayload(model: { id: string }, context: { messages: Array<Record<string, any>> }) {
	return {
		model: model.id,
		max_tokens: 1000,
		stream: true,
		messages: context.messages.flatMap((message) => {
			if (message.role === "user") {
				return [{ role: "user", content: typeof message.content === "string" ? [{ type: "text", text: message.content }] : message.content }];
			}
			if (message.role === "assistant") {
				return [{ role: "assistant", content: message.content.map((part: Record<string, any>) => part.type === "toolCall"
					? { type: "tool_use", id: part.id, name: part.name, input: part.arguments }
					: { type: "text", text: part.text }) }];
			}
			if (message.role === "toolResult") {
				return [{ role: "user", content: [{ type: "tool_result", tool_use_id: message.toolCallId, content: message.content }] }];
			}
			return [];
		}),
	};
}

const realExecute: typeof executeAnthropicCompaction = (options) => executeAnthropicCompaction({
	...options,
	complete: (async (model: { id: string }, context: { messages: Array<Record<string, any>> }, completeOptions: Record<string, any>) => {
		const payload = completeOptions.onPayload(piLikePayload(model, context), model) ?? piLikePayload(model, context);
		const response = await completeOptions.fetch(`${gateway.url}/v1/messages`, { method: "POST", body: JSON.stringify(payload) });
		await response.text();
		return { stopReason: "stop" };
	}) as never,
});

// ── Session (shared across launches) and launches ───────────────────────
type Entry = Record<string, any>;
let ids = 0;
function userEntry(text: string): Entry {
	return { type: "message", id: `u${++ids}`, timestamp: "2026-12-14T05:00:00.000Z", message: { role: "user", content: [{ type: "text", text }], timestamp: 1 } };
}
function toolTurn(): Entry[] {
	const call = `toolu_${++ids}`;
	return [
		{ type: "message", id: `a${ids}`, timestamp: "2026-12-14T05:00:00.000Z", message: { role: "assistant", content: [{ type: "toolCall", id: call, name: "read", arguments: { path: "x" } }], timestamp: 2 } },
		{ type: "message", id: `r${ids}`, timestamp: "2026-12-14T05:00:00.000Z", message: { role: "toolResult", toolCallId: call, toolName: "read", content: [{ type: "text", text: "file text" }], isError: false, timestamp: 3 } },
	];
}
function checkpoint(baseUrl: string, stored: Record<string, unknown>, firstKeptEntryId: string, summary = String(stored.content).trim()): Entry {
	return {
		type: "compaction", id: `c${++ids}`, timestamp: "2026-12-14T05:01:00.000Z", summary, firstKeptEntryId, tokensBefore: 900_000,
		details: createNativeCompactionDetails({ provider: "anthropic", api: "anthropic-messages", model: "claude-opus-5-5", baseUrl, compactedWindow: [stored], compactResponseId: "msg_old" }, ANTHROPIC_COMPACTION_STRATEGY),
	};
}

type Handler = (event: unknown, ctx: unknown) => unknown;
type ToolsApi = { active: string[]; all: Array<Record<string, unknown>> };

function launch(options: {
	broker: string;
	binding?: unknown;
	managed?: boolean;
	branch: Entry[];
	session?: string;
	tools?: ToolsApi;
	authBaseUrl?: string;
}) {
	launchKind(options.managed ?? true);
	clearAnthropicTools(); // a new process has no live request yet
	const handlers = new Map<string, Handler>();
	const fallbackCalls: unknown[] = [];
	const pi: Record<string, unknown> = {
		on: (name: string, handler: Handler) => handlers.set(name, handler),
		getThinkingLevel: () => "high",
		appendEntry: (customType: string, data: unknown) => options.branch.push({ type: "custom", id: `x${++ids}`, customType, data: structuredClone(data) }),
	};
	if (options.tools) {
		pi.getActiveTools = () => [...options.tools!.active];
		pi.getAllTools = () => structuredClone(options.tools!.all);
	}
	(registerExtensionRuntime as (...args: unknown[]) => void)(pi, {
		loadExtensionConfig: () => ({ config: { ...DEFAULT_EXTENSION_CONFIG }, warnings: [] }),
		executeNativeCompaction: async () => ({ ok: false, reason: "network-error" }) as never,
		executeV2Compaction: async () => ({ ok: false, reason: "network-error" }) as never,
		runNativeFallbackCompaction: async () => {
			fallbackCalls.push(true);
			return { ok: false, reason: "no-model-configured" } as never;
		},
		executeAnthropicCompaction: realExecute,
	}, options.binding);
	const model = claude(options.broker);
	const ctx = {
		cwd: "/tmp/pbc-route-test",
		hasUI: false,
		model,
		getSystemPrompt: () => "system prompt",
		modelRegistry: {
			find: () => undefined,
			getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "broker-token", headers: { "x-keep": "1" }, ...(options.authBaseUrl ? { baseUrl: options.authBaseUrl } : {}) }),
		},
		sessionManager: {
			getBranch: () => options.branch,
			getSessionId: () => options.session ?? "session-1",
			getSessionFile: () => undefined,
			getSessionDir: () => "/tmp/pbc-route-test",
			buildSessionContext: () => ({ messages: [] }),
		},
	};
	const call = async (name: string, event: unknown) => {
		const handler = handlers.get(name);
		return handler ? handler(event, ctx) : undefined;
	};
	return {
		model,
		fallbackCalls,
		start: () => call("session_start", { type: "session_start", reason: "startup" }),
		stop: () => call("session_shutdown", { type: "session_shutdown", reason: "quit" }),
		/** An ordinary provider request whose payload Pi built from the branch. Returns what is sent. */
		async request(payload: Record<string, any>) {
			const rewritten = await call("before_provider_request", { type: "before_provider_request", payload }) as Record<string, any> | undefined;
			return rewritten ?? payload;
		},
		/** Pi's session_before_compact; appends the compaction entry as Pi would. */
		async compact(messagesToSummarize: unknown[], firstKeptEntryId: string) {
			const result = await call("session_before_compact", {
				type: "session_before_compact", reason: "manual", signal: new AbortController().signal, customInstructions: undefined,
				preparation: { tokensBefore: 900_000, firstKeptEntryId, messagesToSummarize, turnPrefixMessages: [] },
			}) as { compaction?: Record<string, any>; cancel?: boolean } | undefined;
			if (result?.compaction) {
				options.branch.push({ type: "compaction", id: `c${++ids}`, timestamp: new Date().toISOString(), ...result.compaction });
			}
			return result;
		},
	};
}

/** What Pi sends after a compaction: its summary text first, then the rest. */
function piRequest(summary: string, extra: Record<string, unknown> = {}) {
	return {
		model: "claude-opus-5-5",
		max_tokens: 1000,
		stream: true,
		tools: [{ name: "read", input_schema: { type: "object" } }],
		messages: [
			{ role: "user", content: [{ type: "text", text: `${PREFIX}${summary}${SUFFIX}` }] },
			{ role: "assistant", content: [{ type: "text", text: "kept" }] },
			{ role: "user", content: [{ type: "text", text: "next question" }] },
		],
		...extra,
	};
}

function carriesBlock(sent: Record<string, any>, stored: Record<string, unknown>): boolean {
	return JSON.stringify(sent).includes(String(stored.signature));
}
function decisions(branch: Entry[]) {
	return branch.filter((entry) => entry.type === "custom" && entry.customType === DECISION).map((entry) => entry.data);
}

const BROKER_X = "http://127.0.0.1:41001";
const BROKER_Y = "http://127.0.0.1:41002";
const BROKER_Z = "http://127.0.0.1:41003";
const BROKER_W = "http://127.0.0.1:41004";
let launched: Array<ReturnType<typeof launch>> = [];
function open(options: Parameters<typeof launch>[0]) {
	const handle = launch(options);
	launched.push(handle);
	return handle;
}
afterEach(async () => {
	globalThis.fetch = otherFetch;
	for (const handle of launched) await handle.stop();
	launched = [];
	gateway.bodies = [];
	gateway.replies = [];
	clearAnthropicTools();
});

test("the replay framing is Pi's own", () => {
	expect(PREFIX).toBe(PI_PREFIX);
	expect(SUFFIX).toBe(PI_SUFFIX);
});

// ── R0: legacy checkpoint at a recycled port, managed launch ────────────
describe("R0: a managed launch never replays a block it cannot prove was made on its route", () => {
	const legacyBlock = block("Legacy summary made on upstream A.", "sig-legacy-A");
	function legacySession() {
		const kept = userEntry("kept");
		return { branch: [userEntry("old"), kept, checkpoint(BROKER_X, legacyBlock, kept.id), userEntry("new")], kept };
	}

	const cases: Array<[string, unknown]> = [
		["binding absent", undefined],
		["binding names another broker (stale)", bindingFor(BROKER_Y, TAG_B)],
		["binding invalid", { v: 1, invalid: true, broker: BROKER_X }],
		["binding malformed (untrimmed broker)", { ...bindingFor(BROKER_X, TAG_B), broker: ` ${BROKER_X}` }],
		["binding with a malformed tag", bindingFor(BROKER_X, "pbc-route/v1/XYZ")],
		["binding for another model", bindingFor(BROKER_X, TAG_B, "claude-sonnet-5-5")],
	];
	for (const [name, binding] of cases) {
		test(`legacy URL X + new upstream B reusing X, ${name}: no block on request or summary, no checkpoint`, async () => {
			const { branch } = legacySession();
			const h = open({ broker: BROKER_X, binding, branch });
			await h.start();
			const sent = await h.request(piRequest(legacyBlock.content));
			expect(carriesBlock(sent, legacyBlock)).toBe(false);
			expect(sent.betas ?? []).not.toContain(ANTHROPIC_COMPACTION_BETA);

			const before = branch.filter((entry) => entry.type === "compaction").length;
			const result = await h.compact([branch[3]!.message], branch[3]!.id);
			expect(gateway.bodies).toHaveLength(0);
			expect(result?.compaction).toBeUndefined();
			expect(branch.filter((entry) => entry.type === "compaction")).toHaveLength(before);
			expect(h.fallbackCalls).toHaveLength(1);
		});
	}

	test("legacy URL X under a valid binding for upstream B at X: Pi's summary, then a tagged checkpoint", async () => {
		const { branch } = legacySession();
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_B), branch });
		await h.start();
		const sent = await h.request(piRequest(legacyBlock.content));
		expect(carriesBlock(sent, legacyBlock)).toBe(false);

		await h.compact([branch[3]!.message], branch[3]!.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(carriesBlock(gateway.bodies[0]!, legacyBlock)).toBe(false);
		expect(gateway.bodies[0]!.messages[0].content[0].text).toBe(`${PREFIX}${legacyBlock.content}${SUFFIX}`);
		expect(branch.at(-1)!.details.baseUrl).toBe(TAG_B);
	});

	test("a stale tag for upstream A at recycled X under upstream B's binding: no block", async () => {
		const kept = userEntry("kept");
		const tagged = block("Made on upstream A.", "sig-tag-A");
		const branch = [kept, checkpoint(TAG_A, tagged, kept.id), userEntry("new")];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_B), branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(tagged.content)), tagged)).toBe(false);
		await h.compact([branch[2]!.message], branch[2]!.id);
		expect(carriesBlock(gateway.bodies[0]!, tagged)).toBe(false);
	});

	test("two registrations for one session (duplicate binding): neither reads nor writes a block", async () => {
		const { branch } = legacySession();
		const tagged = block("Made on upstream B.", "sig-tag-B");
		const after = userEntry("after");
		branch.push(checkpoint(TAG_B, tagged, branch[3]!.id), after);
		const first = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_B), branch });
		const second = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_B), branch });
		await first.start();
		await second.start();
		expect(carriesBlock(await first.request(piRequest(tagged.content)), tagged)).toBe(false);
		expect(carriesBlock(await second.request(piRequest(tagged.content)), tagged)).toBe(false);
		await first.compact([after.message], after.id);
		expect(gateway.bodies).toHaveLength(0);
	});

	test("a checkpoint whose route field is a malformed tag never matches", async () => {
		const kept = userEntry("kept");
		const odd = block("Odd.", "sig-odd");
		const branch = [kept, checkpoint("pbc-route/v2/abc", odd, kept.id), userEntry("new")];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_B), branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(odd.content)), odd)).toBe(false);
	});

	test("an unmanaged model whose base URL is in the tag namespace gets no identity", async () => {
		const kept = userEntry("kept");
		const tagged = block("Tagged.", "sig-tagged");
		const branch = [kept, checkpoint(TAG_A, tagged, kept.id), userEntry("new")];
		const h = open({ broker: TAG_A, managed: false, branch });
		expect(carriesBlock(await h.request(piRequest(tagged.content)), tagged)).toBe(false);
	});

	test("resolved auth that sends the request elsewhere: no block, no summary request", async () => {
		const kept = userEntry("kept");
		const tagged = block("Made on upstream B.", "sig-tag-B2");
		const branch = [kept, checkpoint(TAG_B, tagged, kept.id), userEntry("new")];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_B), branch, authBaseUrl: "https://elsewhere.example.net" });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(tagged.content)), tagged)).toBe(false);
		await h.compact([branch[2]!.message], branch[2]!.id);
		expect(gateway.bodies).toHaveLength(0);
	});
});

// ── R1–R4: rotated broker, two restarts, second summary, tag persisted ──
describe("a bound route keeps its block across launches", () => {
	test("R1/R2/R3/R4: compact, restart on a new broker, replay, compact again with the prior block, restart again", async () => {
		const u1 = userEntry("first");
		const kept1 = userEntry("kept one");
		const branch: Entry[] = [u1, kept1];
		const first = block("First summary.", "sig-first");
		const second = { ...block("Second summary.", "sig-second"), extra: { nested: ["opaque", 1] } };
		gateway.replies.push({ id: "msg_first", block: first }, { id: "msg_second", block: second });

		// Launch 1, broker X.
		const l1 = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch });
		await l1.start();
		await l1.compact([u1.message], kept1.id);
		const c1 = branch.at(-1)!;
		expect(c1.type).toBe("compaction");
		expect(c1.details.baseUrl).toBe(TAG_A); // R4
		expect(c1.details.compactResponseId).toBe("msg_first");
		await l1.stop();

		// Launch 2, rotated broker Z, same route: the block is replayed (R1).
		const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch });
		await l2.start();
		const sent = await l2.request(piRequest(first.content));
		expect(sent.messages[0]).toEqual({ role: "assistant", content: [first] });
		expect(sent.betas).toEqual([ANTHROPIC_COMPACTION_BETA]);

		// Second summary on launch 2: its actual payload's m0 is the prior block (R3).
		const u2 = userEntry("second turn");
		const kept2 = userEntry("kept two");
		branch.push(u2, kept2);
		await l2.compact([u2.message], kept2.id);
		expect(gateway.bodies).toHaveLength(2);
		expect(gateway.bodies[1]!.messages[0]).toEqual({ role: "assistant", content: [first] });
		expect(gateway.bodies[1]!.betas.filter((beta: string) => beta === ANTHROPIC_COMPACTION_BETA)).toHaveLength(1);
		const c2 = branch.at(-1)!;
		expect(c2.details.baseUrl).toBe(TAG_A);
		await l2.stop();

		// Launch 3, broker W: the second block (with its extra field) replays byte-equal (R2).
		const l3 = open({ broker: BROKER_W, binding: bindingFor(BROKER_W, TAG_A), branch });
		await l3.start();
		const third = await l3.request(piRequest(second.content));
		expect(JSON.stringify(third.messages[0].content[0])).toBe(JSON.stringify(second));
		expect(JSON.stringify(c2.details.compactedWindow[0])).toBe(JSON.stringify(second));
		expect(carriesBlock(third, first)).toBe(false);
	});

	test("a different upstream, path or tenant header is a different route", () => {
		expect(tagFor(UPSTREAM_A)).not.toBe(tagFor(UPSTREAM_B));
		expect(tagFor(`${UPSTREAM_A}/tenant-1`)).not.toBe(tagFor(`${UPSTREAM_A}/tenant-2`));
		expect(tagFor(UPSTREAM_A, { "x-tenant": "1" })).not.toBe(tagFor(UPSTREAM_A, { "x-tenant": "2" }));
		expect(tagFor(UPSTREAM_A)).not.toBe(tagFor(UPSTREAM_A, null, "rotated-key"));
		// Spelling of the same route does not matter.
		expect(tagFor("HTTPS://Gateway-A.example.net:443/")).toBe(TAG_A);
	});
});

// ── Exact replay ────────────────────────────────────────────────────────
const UNMANAGED_URL = "https://dev1.example.net";
for (const mode of ["bound", "unmanaged"] as const) {
	describe(`exact replay (${mode})`, () => {
		const route = mode === "bound" ? TAG_A : UNMANAGED_URL;
		const openRoute = (branch: Entry[]) => mode === "bound"
			? open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch })
			: open({ broker: UNMANAGED_URL, managed: false, branch });
		function tagged(content: string, extra: Record<string, unknown> = {}) {
			const kept = userEntry("kept");
			const stored = { ...block(content, `sig-${content.length}`), ...extra };
			return { stored, branch: [kept, checkpoint(route, stored, kept.id), userEntry("new")] };
		}

		test("the whole opaque block is sent as stored, the beta once, the tail intact", async () => {
			const { stored, branch } = tagged("  Summary with spaces.  ", { cache_hint: { a: [1, 2] }, encrypted_content: "opaque" });
			const h = openRoute(branch);
			await h.start();
			const request = piRequest(stored.content.trim(), { betas: ["other-beta", ANTHROPIC_COMPACTION_BETA] });
			request.messages[0]!.content.push({ type: "text", text: "same-turn note" } as never);
			const sent = await h.request(request);
			expect(JSON.stringify(sent.messages[0])).toBe(JSON.stringify({ role: "assistant", content: [stored] }));
			expect(sent.messages[1]).toEqual({ role: "user", content: [{ type: "text", text: "same-turn note" }] });
			expect(sent.messages.slice(2)).toEqual(request.messages.slice(1));
			expect(sent.betas).toEqual(["other-beta", ANTHROPIC_COMPACTION_BETA]);
		});

		test("only Pi's exact leading summary is replaced", async () => {
			const { stored, branch } = tagged("Exact summary.");
			const h = openRoute(branch);
			await h.start();
			const substring = piRequest(stored.content);
			substring.messages[0]!.content[0] = { type: "text", text: `Quoted: ${stored.content} (not a summary)` };
			expect(carriesBlock(await h.request(substring), stored)).toBe(false);
			const prefixed = piRequest(stored.content);
			prefixed.messages[0]!.content[0] = { type: "text", text: `note\n${PREFIX}${stored.content}${SUFFIX}` };
			expect(carriesBlock(await h.request(prefixed), stored)).toBe(false);
			expect(carriesBlock(await h.request(piRequest(stored.content)), stored)).toBe(true);
		});

		test("an entry whose summary is not the block's text is not replayed", async () => {
			const kept = userEntry("kept");
			const stored = block("Block text.", "sig-mismatch");
			const branch = [kept, checkpoint(route, stored, kept.id, "Different summary."), userEntry("new")];
			const h = openRoute(branch);
			await h.start();
			expect(carriesBlock(await h.request(piRequest("Different summary.")), stored)).toBe(false);
		});
	});
}

// ── Replay decision records ─────────────────────────────────────────────
describe("replay decision records", () => {
	test("exactly one content-free record per request and per summary decision", async () => {
		const kept = userEntry("kept");
		const stored = block("Secret summary text.", "sig-secret-signature");
		const branch: Entry[] = [userEntry("nothing compacted yet")];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch });
		await h.start();
		await h.request(piRequest("x"));
		expect(decisions(branch)).toHaveLength(0); // no compaction, nothing to decide

		const fresh = userEntry("new");
		branch.push(kept, checkpoint(TAG_A, stored, kept.id), fresh);
		await h.request(piRequest(stored.content));
		expect(decisions(branch)).toHaveLength(1);
		expect(decisions(branch)[0]).toMatchObject({ path: "request", decision: "inserted", reason: "ok", beta: true });
		expect(decisions(branch)[0].routeTag).toMatch(/^[0-9a-f]{8}$/);
		expect(decisions(branch)[0].blockSha8).toMatch(/^[0-9a-f]{8}$/);

		await h.request(piRequest("something else"));
		expect(decisions(branch)).toHaveLength(2);
		expect(decisions(branch)[1]).toMatchObject({ decision: "declined", reason: "leading-summary-mismatch", beta: false });

		await h.compact([fresh.message], fresh.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(decisions(branch)).toHaveLength(3);
		expect(decisions(branch)[2]).toMatchObject({ path: "summarize", decision: "inserted", reason: "ok", beta: true });

		const text = JSON.stringify(decisions(branch));
		for (const secret of [stored.content, stored.signature, "broker-token", "x-keep", TAG_A, BROKER_X]) {
			expect(text).not.toContain(secret);
		}
	});

	test("a declined launch records why, once per decision", async () => {
		const kept = userEntry("kept");
		const stored = block("Legacy.", "sig-legacy");
		const branch: Entry[] = [kept, checkpoint(BROKER_X, stored, kept.id), userEntry("new")];
		const unbound = open({ broker: BROKER_X, branch });
		await unbound.start();
		await unbound.request(piRequest(stored.content));
		await unbound.compact([branch[2]!.message], branch[2]!.id);
		expect(decisions(branch).map((d) => [d.path, d.decision, d.reason])).toEqual([
			["request", "declined", "no-binding"],
			["summarize", "declined", "no-binding"],
		]);
		await unbound.stop();

		const bound = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch });
		await bound.start();
		await bound.request(piRequest(stored.content));
		expect(decisions(branch).at(-1)).toMatchObject({ path: "request", decision: "declined", reason: "legacy" });
		expect(decisions(branch)).toHaveLength(3);
	});

	test("an unmanaged launch writes no records", async () => {
		const kept = userEntry("kept");
		const stored = block("Plain.", "sig-plain");
		const branch: Entry[] = [kept, checkpoint("https://dev1.example.net", stored, kept.id), userEntry("new")];
		const h = open({ broker: "https://dev1.example.net", managed: false, branch });
		expect(carriesBlock(await h.request(piRequest(stored.content)), stored)).toBe(true);
		expect(decisions(branch)).toHaveLength(0);
	});
});

// ── Raw provider id ─────────────────────────────────────────────────────
describe("raw provider message id", () => {
	test("a padded msg_ id is not made valid by trimming", async () => {
		const u1 = userEntry("first");
		const kept = userEntry("kept");
		const managed: Entry[] = [u1, kept];
		gateway.replies.push({ id: " msg_padded ", block: block("Padded.") });
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch: managed });
		await h.start();
		const result = await h.compact([u1.message], kept.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(result?.compaction).toBeUndefined();
		expect(managed.filter((entry) => entry.type === "compaction")).toHaveLength(0);

		const plain: Entry[] = [u1, kept];
		gateway.replies.push({ id: " msg_padded ", block: block("Padded.") });
		const u = open({ broker: "https://dev1.example.net", managed: false, branch: plain });
		const unmanaged = await u.compact([u1.message], kept.id);
		expect(unmanaged?.compaction?.details.compactResponseId).toBeUndefined();
	});
});

// ── Cold tool declarations ──────────────────────────────────────────────
describe("cold manual compaction uses Pi's projected declarations or declines", () => {
	const definitions = [
		{ name: "read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } } }, exposure: "direct", sourceInfo: { path: "/launch-1/read" } },
		{ name: "bash", description: "Run a command", parameters: { type: "object" }, exposure: "direct", sourceInfo: { path: "/launch-1/bash" } },
		{ name: "codemode", description: "Run code", parameters: { type: "object" }, exposure: "direct", sourceInfo: { path: "/launch-1/codemode" } },
		{ name: "hidden_tool", description: "Hidden by a loadout hook", parameters: { type: "object" }, exposure: "direct", sourceInfo: { path: "/launch-1/hidden" } },
	];
	// The wire declarations: projected order and description, the hidden one left out.
	const wireTools = [
		{ name: "read", description: "Read a file", input_schema: { type: "object", properties: { path: { type: "string" } }, required: [] } },
		{ name: "bash", description: "Run a command", input_schema: { type: "object", properties: {}, required: [] } },
		{ name: "codemode", description: "Run code. Callable: read, bash.", input_schema: { type: "object", properties: {}, required: [] }, cache_control: { type: "ephemeral" } },
		{ name: "__pi_deferred_placeholder__", description: "placeholder", input_schema: { type: "object", properties: {}, required: [] }, defer_loading: true },
	];
	const active = ["read", "bash", "codemode", "hidden_tool"];

	/** Launch 1 makes one live request (warm), then the process ends. */
	async function warmSession() {
		const u1 = userEntry("look at x");
		const [call, result] = toolTurn();
		const kept = userEntry("kept");
		const branch: Entry[] = [u1, call!, result!, kept];
		const l1 = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools: { active, all: definitions } });
		await l1.start();
		await l1.request({ ...piRequest("x"), messages: [{ role: "user", content: [{ type: "text", text: "look at x" }] }], tools: wireTools });
		await l1.compact([u1.message, call!.message, result!.message], kept.id);
		const warmTools = gateway.bodies[0]!.tools;
		await l1.stop();
		gateway.bodies = [];
		branch.splice(branch.findIndex((entry) => entry.type === "compaction"), 1); // the warm run is the reference only
		return { branch, u1, call: call!, result: result!, kept, warmTools };
	}

	test("cold: byte-equal to the warm run's declarations (order, overridden description, hidden left out)", async () => {
		const { branch, u1, call, result, kept, warmTools } = await warmSession();
		expect(JSON.stringify(warmTools)).toBe(JSON.stringify(wireTools));
		const relaunchDefinitions = definitions.map((definition) => ({ ...definition, sourceInfo: { path: "/launch-2/x" } }));
		const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch, tools: { active, all: relaunchDefinitions } });
		await l2.start();
		await l2.compact([u1.message, call.message, result.message], kept.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(JSON.stringify(gateway.bodies[0]!.tools)).toBe(JSON.stringify(warmTools));
	});

	const declines: Array<[string, Partial<ToolsApi>]> = [
		["a tool is missing from the snapshot (partial)", { active: [...active, "mcp__late"] }],
		["the active tools are reordered", { active: ["bash", "read", "codemode", "hidden_tool"] }],
		["a hidden declaration is now shown (active set changed)", { active: ["read", "bash", "codemode"] }],
		["a definition changed (description override inputs)", { all: definitions.map((d) => d.name === "codemode" ? { ...d, description: "Run code v2" } : d) }],
	];
	for (const [name, change] of declines) {
		test(`cold with tool history, ${name}: no request, no checkpoint`, async () => {
			const { branch, u1, call, result, kept } = await warmSession();
			const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch, tools: { active: change.active ?? active, all: change.all ?? definitions } });
			await l2.start();
			const outcome = await l2.compact([u1.message, call.message, result.message], kept.id);
			expect(gateway.bodies).toHaveLength(0);
			expect(outcome?.compaction).toBeUndefined();
			expect(branch.filter((entry) => entry.type === "compaction")).toHaveLength(0);
		});
	}

	test("cold with tool history and no snapshot at all: no request", async () => {
		const u1 = userEntry("look");
		const [call, result] = toolTurn();
		const kept = userEntry("kept");
		const branch: Entry[] = [u1, call!, result!, kept];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools: { active, all: definitions } });
		await h.start();
		await h.compact([u1.message, call!.message, result!.message], kept.id);
		expect(gateway.bodies).toHaveLength(0);
	});

	test("cold without tool history needs no declarations", async () => {
		const u1 = userEntry("just text");
		const kept = userEntry("kept");
		const branch: Entry[] = [u1, kept];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools: { active, all: definitions } });
		await h.start();
		await h.compact([u1.message], kept.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(gateway.bodies[0]!.tools).toBeUndefined();
	});

	test("the snapshot is written once while nothing changes", async () => {
		const branch: Entry[] = [userEntry("a")];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools: { active, all: definitions } });
		await h.start();
		const payload = { ...piRequest("x"), tools: wireTools };
		await h.request(payload);
		await h.request(payload);
		expect(branch.filter((entry) => entry.customType === TOOLS_ENTRY)).toHaveLength(1);
		await h.request({ ...payload, tools: wireTools.slice(1) });
		expect(branch.filter((entry) => entry.customType === TOOLS_ENTRY)).toHaveLength(2);
	});
});
