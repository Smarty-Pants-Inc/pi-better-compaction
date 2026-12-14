/**
 * Managed Anthropic route identity (cold restart keeps the signed block),
 * downgrade-safe replay, replay decision records, raw message ids and cold tool
 * declarations.
 *
 * Every case is one of two kinds, named in its title:
 * - `RED <id>`: a caught failure. It fails on the tree it names, at the symptom
 *   it names, and passes here. `P4` is the recorded restart fault on the base
 *   b7990646; `F1`–`F5` are review findings on 66927b80, and `G1`–`G5` review
 *   findings on 26dca55b.
 * - `guard`: a never-OK property (a wrong-route replay, a malformed identity, a
 *   lost tail, a credential in a record). It need not fail on an older tree.
 *
 * Self-contained on purpose: it imports only modules that also exist on both
 * older trees, so each case reports on its own there.
 */
import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createHmac } from "node:crypto";
import { chmodSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as compaction from "./anthropic-compaction";
import { ANTHROPIC_COMPACTION_BETA, clearAnthropicTools, executeAnthropicCompaction } from "./anthropic-compaction";
import { redactValue } from "./debug";
import { registerExtensionRuntime } from "./extension-runtime";
import { cloneMessages, testEvents } from "../test/credential-guard-events";
import { ANTHROPIC_COMPACTION_STRATEGY, DEFAULT_EXTENSION_CONFIG, createNativeCompactionDetails } from "./types";
import { COMPACTION_SUMMARY_PREFIX as PI_PREFIX, COMPACTION_SUMMARY_SUFFIX as PI_SUFFIX } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/messages.js";

const PREFIX = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
const SUFFIX = "\n</summary>";
const DECISION = "pi-better-compaction.anthropic-replay-decision";
const KEY = "route-key-for-tests-only";

// ── Reference route tag (the launcher computes it; pbc only compares) ───
function canonical(url: string): string {
	const u = new URL(url);
	return `${u.protocol}//${u.host.toLowerCase()}${u.pathname.replace(/\/+$/, "")}`;
}
function tagFor(upstream: string): string {
	const material = JSON.stringify(["paperclip-pi-route/v1", "anthropic", "messages", canonical(upstream), "bearer", null]);
	return `pbc-route/v1/${createHmac("sha256", KEY).update(material).digest("hex")}`;
}
const TAG_A = tagFor("https://gateway-a.example.net");
const TAG_B = tagFor("https://gateway-b.example.net");

function claude(broker: string) {
	return { provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5-5", baseUrl: broker, input: ["text"], reasoning: true };
}
function bindingFor(broker: string, tag: string, model = "claude-opus-5-5") {
	return { v: 1, provider: "anthropic", api: "anthropic-messages", model, broker, tag };
}

// ── Launch directories: the launcher's per-launch route mask ────────────
// `managed`: route-mask.json with the launch's expected binding (as the launcher
// writes it); `legacy-mask`: today's driver mask, without a binding; `unreadable`:
// the mask exists but cannot be checked; `unmanaged`: no mask.
type MaskKind = "managed" | "legacy-mask" | "unreadable" | "unmanaged";
const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
const lockedDirs: string[] = [];
function launchDir(kind: MaskKind, expected: unknown): string {
	const dir = mkdtempSync(join(tmpdir(), `pbc-route-${kind}-`));
	if (kind === "managed") writeFileSync(join(dir, "route-mask.json"), JSON.stringify({ forms: [], binding: expected }));
	if (kind === "legacy-mask" || kind === "unreadable") writeFileSync(join(dir, "route-mask.json"), JSON.stringify({ forms: [] }));
	if (kind === "unreadable") {
		chmodSync(dir, 0o000);
		lockedDirs.push(dir);
	}
	return dir;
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

/** The summary request through a stand-in for pi-ai; `serializedModel` is the model id its payload carries. */
function executeVia(serializedModel?: string): typeof executeAnthropicCompaction {
	return (options) => executeAnthropicCompaction({
		...options,
		complete: (async (model: { id: string }, context: { messages: Array<Record<string, any>> }, completeOptions: Record<string, any>) => {
			const built = piLikePayload({ id: serializedModel ?? model.id }, context);
			const payload = completeOptions.onPayload(built, model) ?? built;
			const response = await completeOptions.fetch(`${gateway.url}/v1/messages`, { method: "POST", body: JSON.stringify(payload) });
			await response.text();
			return { stopReason: "stop" };
		}) as never,
	});
}

// ── Session (shared across launches) and launches ───────────────────────
type Entry = Record<string, any>;
let ids = 0;
function userEntry(text: string): Entry {
	return { type: "message", id: `u${++ids}`, timestamp: "2026-12-14T05:00:00.000Z", message: { role: "user", content: [{ type: "text", text }], timestamp: 1 } };
}
function toolTurn(name = "read"): Entry[] {
	const call = `toolu_${++ids}`;
	return [
		{ type: "message", id: `a${ids}`, timestamp: "2026-12-14T05:00:00.000Z", message: { role: "assistant", content: [{ type: "toolCall", id: call, name, arguments: { path: "x" } }], timestamp: 2 } },
		{ type: "message", id: `r${ids}`, timestamp: "2026-12-14T05:00:00.000Z", message: { role: "toolResult", toolCallId: call, toolName: name, content: [{ type: "text", text: "file text" }], isError: false, timestamp: 3 } },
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
	/** The registration's third argument (the generated wrapper's binding). */
	binding?: unknown;
	/** The binding the launcher wrote into this launch's route mask; default: `binding`. */
	expected?: unknown;
	mask?: MaskKind;
	branch: Entry[];
	session?: string;
	tools?: ToolsApi;
	authBaseUrl?: string;
	execute?: typeof executeAnthropicCompaction;
}) {
	process.env.PI_CODING_AGENT_DIR = launchDir(options.mask ?? "managed", "expected" in options ? options.expected : options.binding);
	clearAnthropicTools(); // a new process has no live request yet
	const handlers = new Map<string, Handler[]>();
	const fallbackCalls: unknown[] = [];
	const pi: Record<string, unknown> = {
		on: (name: string, handler: Handler) => { handlers.set(name, [...(handlers.get(name) ?? []), handler]); },
		getThinkingLevel: () => "high",
		events: testEvents(cloneMessages),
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
		executeAnthropicCompaction: options.execute ?? executeVia(),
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
		let result: unknown;
		for (const handler of handlers.get(name) ?? []) { const r = await handler(event, ctx); if (r !== undefined) result = r; }
		return result;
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
function compactions(branch: Entry[]) {
	return branch.filter((entry) => entry.type === "compaction");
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
	for (const dir of lockedDirs.splice(0)) chmodSync(dir, 0o700);
});

test("guard: pbc frames the replayed summary exactly as Pi does", () => {
	const ours = compaction as unknown as Record<string, unknown>;
	expect(ours.COMPACTION_SUMMARY_PREFIX).toBe(PI_PREFIX);
	expect(ours.COMPACTION_SUMMARY_SUFFIX).toBe(PI_SUFFIX);
	expect(PREFIX).toBe(PI_PREFIX);
	expect(SUFFIX).toBe(PI_SUFFIX);
});

// ── F1: only the launch's expected binding proves the route ─────────────
describe("F1: a managed launch replays and writes only under the launcher's expected binding", () => {
	// Upstream B now reuses broker port X. The generated registration is stale: it
	// still names (X, tag A). The launcher's mask for this launch expects (X, tag B).
	const STALE = bindingFor(BROKER_X, TAG_A);
	const EXPECTED = bindingFor(BROKER_X, TAG_B);
	function taggedA() {
		const kept = userEntry("kept");
		const stored = block("Made on upstream A.", "sig-stale-binding-A");
		const fresh = userEntry("new");
		return { stored, fresh, branch: [kept, checkpoint(TAG_A, stored, kept.id), fresh] };
	}

	test("RED F1a (66927b80: the A block is sent): stale binding (X, A) at upstream B, ordinary request", async () => {
		const { stored, branch } = taggedA();
		const h = open({ broker: BROKER_X, binding: STALE, expected: EXPECTED, branch });
		await h.start();
		const sent = await h.request(piRequest(stored.content));
		expect(carriesBlock(sent, stored)).toBe(false);
		expect(sent.betas ?? []).not.toContain(ANTHROPIC_COMPACTION_BETA);
	});

	test("RED F1b (66927b80: the A block leads the summary request): stale binding (X, A) at upstream B, summary", async () => {
		const { stored, fresh, branch } = taggedA();
		const h = open({ broker: BROKER_X, binding: STALE, expected: EXPECTED, branch });
		await h.start();
		await h.compact([fresh.message], fresh.id);
		expect(gateway.bodies.some((body) => carriesBlock(body, stored))).toBe(false);
	});

	test("RED F1c (66927b80: B's checkpoint is stored under tag A): stale binding (X, A) at upstream B writes no checkpoint", async () => {
		const kept = userEntry("kept");
		const legacy = block("Legacy, made at URL X.", "sig-legacy-X");
		const fresh = userEntry("new");
		const branch: Entry[] = [kept, checkpoint(BROKER_X, legacy, kept.id), fresh];
		const h = open({ broker: BROKER_X, binding: STALE, expected: EXPECTED, branch });
		await h.start();
		await h.compact([fresh.message], fresh.id);
		expect(compactions(branch).map((entry) => entry.details?.baseUrl)).not.toContain(TAG_A);
		expect(compactions(branch)).toHaveLength(1);
		expect(gateway.bodies).toHaveLength(0);
	});

	test("RED F1d (66927b80: the block is sent): a mask without an expected binding proves no route", async () => {
		const { stored, fresh, branch } = taggedA();
		const h = open({ broker: BROKER_X, binding: STALE, mask: "legacy-mask", branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(stored.content)), stored)).toBe(false);
		await h.compact([fresh.message], fresh.id);
		expect(gateway.bodies).toHaveLength(0);
	});

	test.skipIf(process.getuid?.() === 0)("RED F1e (66927b80: unmanaged URL match, the block is sent): a route mask that cannot be checked, no binding", async () => {
		const kept = userEntry("kept");
		const legacy = block("Legacy, made at URL X.", "sig-legacy-unreadable");
		const fresh = userEntry("new");
		const branch: Entry[] = [kept, checkpoint(BROKER_X, legacy, kept.id), fresh];
		const h = open({ broker: BROKER_X, mask: "unreadable", branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(legacy.content)), legacy)).toBe(false);
		await h.compact([fresh.message], fresh.id);
		expect(gateway.bodies).toHaveLength(0);
		expect(compactions(branch)).toHaveLength(1);
	});

	test("guard: a binding equal to the expected one, but not for the live broker, gets nothing", async () => {
		const { stored, branch } = taggedA();
		const other = bindingFor(BROKER_Y, TAG_A);
		const h = open({ broker: BROKER_X, binding: other, expected: other, branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(stored.content)), stored)).toBe(false);
	});
});

// ── R0: legacy checkpoint at a recycled port, managed launch ────────────
describe("R0: a managed launch never replays a block it cannot prove was made on its route", () => {
	const legacyBlock = block("Legacy summary made on upstream A.", "sig-legacy-A");
	const EXPECTED = bindingFor(BROKER_X, TAG_B);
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
		test(`RED P4/R0 (b7990646: the legacy block is sent): legacy URL X + new upstream B reusing X, ${name}`, async () => {
			const { branch } = legacySession();
			const h = open({ broker: BROKER_X, binding, expected: EXPECTED, branch });
			await h.start();
			const sent = await h.request(piRequest(legacyBlock.content));
			expect(carriesBlock(sent, legacyBlock)).toBe(false);
			expect(sent.betas ?? []).not.toContain(ANTHROPIC_COMPACTION_BETA);

			const before = compactions(branch).length;
			const result = await h.compact([branch[3]!.message], branch[3]!.id);
			expect(gateway.bodies).toHaveLength(0);
			expect(result?.compaction).toBeUndefined();
			expect(compactions(branch)).toHaveLength(before);
			expect(h.fallbackCalls).toHaveLength(1);
		});
	}

	test("RED P4/R0 (b7990646: the legacy block is sent): legacy URL X under the expected binding for B, then a tagged checkpoint", async () => {
		const { branch } = legacySession();
		const h = open({ broker: BROKER_X, binding: EXPECTED, branch });
		await h.start();
		const sent = await h.request(piRequest(legacyBlock.content));
		expect(carriesBlock(sent, legacyBlock)).toBe(false);

		await h.compact([branch[3]!.message], branch[3]!.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(carriesBlock(gateway.bodies[0]!, legacyBlock)).toBe(false);
		expect(gateway.bodies[0]!.messages[0].content[0].text).toBe(`${PREFIX}${legacyBlock.content}${SUFFIX}`);
		expect(branch.at(-1)!.details.baseUrl).toBe(TAG_B);
	});

	test("guard: a tag for upstream A is not replayed under upstream B's expected binding", async () => {
		const kept = userEntry("kept");
		const tagged = block("Made on upstream A.", "sig-tag-A");
		const branch = [kept, checkpoint(TAG_A, tagged, kept.id), userEntry("new")];
		const h = open({ broker: BROKER_X, binding: EXPECTED, branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(tagged.content)), tagged)).toBe(false);
		await h.compact([branch[2]!.message], branch[2]!.id);
		expect(carriesBlock(gateway.bodies[0]!, tagged)).toBe(false);
	});

	test("RED P4/R0 (b7990646: an unexpected summary request is sent): two registrations for one session read and write nothing", async () => {
		const { branch } = legacySession();
		const tagged = block("Made on upstream B.", "sig-tag-B");
		const after = userEntry("after");
		branch.push(checkpoint(TAG_B, tagged, branch[3]!.id), after);
		const first = open({ broker: BROKER_X, binding: EXPECTED, branch });
		const second = open({ broker: BROKER_X, binding: EXPECTED, branch });
		await first.start();
		await second.start();
		expect(carriesBlock(await first.request(piRequest(tagged.content)), tagged)).toBe(false);
		expect(carriesBlock(await second.request(piRequest(tagged.content)), tagged)).toBe(false);
		await first.compact([after.message], after.id);
		expect(gateway.bodies).toHaveLength(0);
	});

	test("guard: a checkpoint whose route field is a malformed tag never matches", async () => {
		const kept = userEntry("kept");
		const odd = block("Odd.", "sig-odd");
		const branch = [kept, checkpoint("pbc-route/v2/abc", odd, kept.id), userEntry("new")];
		const h = open({ broker: BROKER_X, binding: EXPECTED, branch });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(odd.content)), odd)).toBe(false);
	});

	test("guard: an unmanaged model whose base URL is in the tag namespace gets no identity", async () => {
		const kept = userEntry("kept");
		const tagged = block("Tagged.", "sig-tagged");
		const branch = [kept, checkpoint(TAG_A, tagged, kept.id), userEntry("new")];
		const h = open({ broker: TAG_A, mask: "unmanaged", branch });
		expect(carriesBlock(await h.request(piRequest(tagged.content)), tagged)).toBe(false);
	});

	test("guard: resolved auth that sends the request elsewhere: no block, no summary request", async () => {
		const kept = userEntry("kept");
		const tagged = block("Made on upstream B.", "sig-tag-B2");
		const branch = [kept, checkpoint(TAG_B, tagged, kept.id), userEntry("new")];
		const h = open({ broker: BROKER_X, binding: EXPECTED, branch, authBaseUrl: "https://elsewhere.example.net" });
		await h.start();
		expect(carriesBlock(await h.request(piRequest(tagged.content)), tagged)).toBe(false);
		await h.compact([branch[2]!.message], branch[2]!.id);
		expect(gateway.bodies).toHaveLength(0);
	});
});

// ── R1–R4: each its own caught RED against the recorded restart fault ───
describe("a bound route keeps its block across launches", () => {
	/** Launch 1 on broker X compacts once and ends. */
	async function firstLaunch(firstBlock: Record<string, unknown>) {
		const u1 = userEntry("first");
		const kept1 = userEntry("kept one");
		const branch: Entry[] = [u1, kept1];
		gateway.replies.push({ id: "msg_first", block: firstBlock });
		const l1 = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch });
		await l1.start();
		await l1.compact([u1.message], kept1.id);
		await l1.stop();
		return branch;
	}

	test("RED P4/R1 (b7990646: Pi's plain summary, no block, no beta): a restart on a rotated broker replays the block", async () => {
		const first = block("First summary.", "sig-r1");
		const branch = await firstLaunch(first);
		const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch });
		await l2.start();
		const sent = await l2.request(piRequest(first.content));
		expect(sent.messages[0]).toEqual({ role: "assistant", content: [first] });
		expect(sent.betas).toEqual([ANTHROPIC_COMPACTION_BETA]);
	});

	test("RED P4/R2 (b7990646: no block after the second restart): two restarts, the second block replays byte-equal", async () => {
		const first = block("First summary.", "sig-r2-first");
		const second = { ...block("Second summary.", "sig-r2-second"), extra: { nested: ["opaque", 1] } };
		const branch = await firstLaunch(first);
		gateway.replies.push({ id: "msg_second", block: second });
		const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch });
		await l2.start();
		const u2 = userEntry("second turn");
		const kept2 = userEntry("kept two");
		branch.push(u2, kept2);
		await l2.compact([u2.message], kept2.id);
		await l2.stop();

		const l3 = open({ broker: BROKER_W, binding: bindingFor(BROKER_W, TAG_A), branch });
		await l3.start();
		const third = await l3.request(piRequest(second.content));
		expect(JSON.stringify(third.messages[0].content?.[0])).toBe(JSON.stringify(second));
		expect(carriesBlock(third, first)).toBe(false);
	});

	test("RED P4/R3 (b7990646: m0 is Pi's text summary): after a restart, the second summary request leads with the prior block", async () => {
		const first = block("First summary.", "sig-r3");
		const branch = await firstLaunch(first);
		const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch });
		await l2.start();
		const u2 = userEntry("second turn");
		const kept2 = userEntry("kept two");
		branch.push(u2, kept2);
		await l2.compact([u2.message], kept2.id);
		expect(gateway.bodies).toHaveLength(2);
		expect(gateway.bodies[1]!.messages[0]).toEqual({ role: "assistant", content: [first] });
		expect(gateway.bodies[1]!.betas.filter((beta: string) => beta === ANTHROPIC_COMPACTION_BETA)).toHaveLength(1);
	});

	test("RED P4/R4 (b7990646: details.baseUrl is broker URL X): a bound checkpoint stores the route tag", async () => {
		const branch = await firstLaunch(block("First summary.", "sig-r4"));
		const c1 = branch.at(-1)!;
		expect(c1.type).toBe("compaction");
		expect(c1.details.baseUrl).toBe(TAG_A);
		expect(c1.details.compactResponseId).toBe("msg_first");
	});
});

// ── Exact replay ────────────────────────────────────────────────────────
const UNMANAGED_URL = "https://dev1.example.net";
for (const mode of ["bound", "unmanaged"] as const) {
	describe(`exact replay (${mode})`, () => {
		const route = mode === "bound" ? TAG_A : UNMANAGED_URL;
		const openRoute = (branch: Entry[]) => mode === "bound"
			? open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch })
			: open({ broker: UNMANAGED_URL, mask: "unmanaged", branch });
		function tagged(content: string, extra: Record<string, unknown> = {}) {
			const kept = userEntry("kept");
			const stored = { ...block(content, `sig-${content.length}`), ...extra };
			return { stored, branch: [kept, checkpoint(route, stored, kept.id), userEntry("new")] };
		}

		test("guard: the whole opaque block is sent as stored, the beta once, the tail intact", async () => {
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

		test("guard: only Pi's exact leading summary is replaced", async () => {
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

		test("guard: an entry whose summary is not the block's text is not replayed", async () => {
			const kept = userEntry("kept");
			const stored = block("Block text.", "sig-mismatch");
			const branch = [kept, checkpoint(route, stored, kept.id, "Different summary."), userEntry("new")];
			const h = openRoute(branch);
			await h.start();
			expect(carriesBlock(await h.request(piRequest("Different summary.")), stored)).toBe(false);
		});
	});
}

// ── F3: the summary request's final model check ─────────────────────────
test("RED F3 (66927b80: the block is inserted): a summary request serialized for another model carries no prior block", async () => {
	const kept = userEntry("kept");
	const stored = block("Prior summary.", "sig-f3");
	const fresh = userEntry("new");
	const branch: Entry[] = [kept, checkpoint(TAG_A, stored, kept.id), fresh];
	const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, execute: executeVia("claude-opus-5-5-preview") });
	await h.start();
	await h.compact([fresh.message], fresh.id);
	expect(gateway.bodies).toHaveLength(1);
	expect(gateway.bodies[0]!.model).toBe("claude-opus-5-5-preview");
	expect(carriesBlock(gateway.bodies[0]!, stored)).toBe(false);
});

test("RED G3 (26dca55b: the preview model's block is stored under the live model): a summary serialized for another model is stored under that model", async () => {
	const kept = userEntry("kept");
	const stored = block("Prior summary.", "sig-g3-prior");
	const fresh = userEntry("new");
	const branch: Entry[] = [kept, checkpoint(TAG_A, stored, kept.id), fresh];
	const made = block("Made by the preview model.", "sig-g3-preview");
	gateway.replies.push({ id: "msg_preview", block: made });
	const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, execute: executeVia("claude-opus-5-5-preview") });
	await h.start();
	await h.compact([fresh.message], fresh.id);
	expect(gateway.bodies).toHaveLength(1);
	expect(branch.at(-1)!.details.model).toBe("claude-opus-5-5-preview");
	expect(carriesBlock(await h.request(piRequest(made.content)), made)).toBe(false);
});

// ── F4: a credential in an unmanaged base URL ───────────────────────────
describe("F4: URL userinfo is neither stored nor logged", () => {
	const SECRET_URL = "https://alice:pa55-secret@dev1.example.net";

	test("RED F4a (66927b80: details.baseUrl keeps the password): an unmanaged checkpoint stores the URL without userinfo", async () => {
		const u1 = userEntry("first");
		const kept = userEntry("kept");
		const branch: Entry[] = [u1, kept];
		const h = open({ broker: SECRET_URL, mask: "unmanaged", branch });
		await h.compact([u1.message], kept.id);
		expect(compactions(branch)).toHaveLength(1);
		expect(JSON.stringify(branch)).not.toContain("pa55-secret");
		expect(branch.at(-1)!.details.baseUrl).toMatch(/^https:\/\/dev1\.example\.net(#pbc-cred-[0-9a-f]{16})?$/);
	});

	test("RED G4a (26dca55b: one identity for two users): URLs that differ only in userinfo do not share a block", async () => {
		const u1 = userEntry("first");
		const kept = userEntry("kept");
		const branch: Entry[] = [u1, kept];
		const alices = block("Alice's summary.", "sig-g4-alice");
		gateway.replies.push({ id: "msg_alice", block: alices });
		const alice = open({ broker: SECRET_URL, mask: "unmanaged", branch });
		await alice.compact([u1.message], kept.id);
		expect(compactions(branch)).toHaveLength(1);
		expect(carriesBlock(await alice.request(piRequest(alices.content)), alices)).toBe(true);
		const bob = open({ broker: "https://bob:b0b-secret@dev1.example.net", mask: "unmanaged", branch });
		expect(carriesBlock(await bob.request(piRequest(alices.content)), alices)).toBe(false);
	});

	test("RED G4b (26dca55b: the query credential is stored): an unmanaged checkpoint stores no query credential", async () => {
		const u1 = userEntry("first");
		const kept = userEntry("kept");
		const branch: Entry[] = [u1, kept];
		const made = block("Made with key one.", "sig-g4-key1");
		gateway.replies.push({ id: "msg_key1", block: made });
		const h = open({ broker: "https://dev1.example.net/v1?api_key=q-secret-1", mask: "unmanaged", branch });
		await h.compact([u1.message], kept.id);
		expect(compactions(branch)).toHaveLength(1);
		expect(JSON.stringify(branch)).not.toContain("q-secret-1");
		expect(branch.at(-1)!.details.baseUrl).toMatch(/^https:\/\/dev1\.example\.net\/v1#pbc-cred-[0-9a-f]{16}$/);
		// Still one identity per URL: the same key replays, another key does not.
		expect(carriesBlock(await h.request(piRequest(made.content)), made)).toBe(true);
		const other = open({ broker: "https://dev1.example.net/v1?api_key=q-secret-2", mask: "unmanaged", branch });
		expect(carriesBlock(await other.request(piRequest(made.content)), made)).toBe(false);
	});

	test("RED G4c (26dca55b: the password after a raw '@' is written): debug output redacts the whole userinfo and query credentials", () => {
		const raw = "https://alice:p@ss-w0rd@dev1.example.net/v1?api_key=q-secret&x=1";
		const redacted = JSON.stringify(redactValue({ baseUrl: raw, note: `failed at ${raw}` }));
		expect(redacted).not.toContain("ss-w0rd");
		expect(redacted).not.toContain("q-secret");
		expect(redacted).toContain("dev1.example.net/v1");
		expect(redacted).toContain("x=1");
	});

	test("RED F4b (66927b80: the password is written): debug output redacts URL userinfo", () => {
		const redacted = JSON.stringify(redactValue({ event: "x", baseUrl: SECRET_URL, note: `failed at ${SECRET_URL}/v1/messages` }));
		expect(redacted).not.toContain("pa55-secret");
		expect(redacted).not.toContain("alice");
		expect(redacted).toContain("dev1.example.net");
	});
});

// ── Replay decision records ─────────────────────────────────────────────
describe("replay decision records", () => {
	test("guard: a decision record carries no content, signature, token, header, tag or URL", async () => {
		const kept = userEntry("kept");
		const stored = block("Secret summary text.", "sig-secret-signature");
		const fresh = userEntry("new");
		const branch: Entry[] = [kept, checkpoint(TAG_A, stored, kept.id), fresh];
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch });
		await h.start();
		await h.request(piRequest(stored.content));
		await h.request(piRequest("something else"));
		await h.compact([fresh.message], fresh.id);
		expect(decisions(branch).length).toBeGreaterThan(0);
		const text = JSON.stringify(decisions(branch));
		for (const secret of [stored.content, stored.signature, "broker-token", "x-keep", TAG_A, BROKER_X]) {
			expect(text).not.toContain(secret);
		}
	});

	test("RED F5 (66927b80: beta true): a summary declined before any request records beta false", async () => {
		const kept = userEntry("kept");
		const stored = block("Made on A.", "sig-f5");
		const fresh = userEntry("new");
		const branch: Entry[] = [kept, checkpoint(TAG_A, stored, kept.id), fresh];
		const stale = bindingFor(BROKER_Y, TAG_A);
		const h = open({ broker: BROKER_X, binding: stale, expected: stale, branch });
		await h.start();
		await h.compact([fresh.message], fresh.id);
		expect(gateway.bodies).toHaveLength(0);
		const summarize = decisions(branch).filter((d) => d.path === "summarize");
		expect(summarize).toHaveLength(1);
		expect(summarize[0]).toMatchObject({ decision: "declined", beta: false });
	});

	test("RED G5 (26dca55b: beta true): a summary request built but never sent records beta false", async () => {
		const kept = userEntry("kept");
		const stored = block("Made on A.", "sig-g5");
		const fresh = userEntry("new");
		const branch: Entry[] = [kept, checkpoint(TAG_A, stored, kept.id), fresh];
		// pi-ai builds the payload, then fails before the transport is called.
		const failBeforeFetch: typeof executeAnthropicCompaction = (options) => executeAnthropicCompaction({
			...options,
			complete: (async (model: { id: string }, context: { messages: Array<Record<string, any>> }, completeOptions: Record<string, any>) => {
				completeOptions.onPayload(piLikePayload(model, context), model);
				throw new Error("client setup failed");
			}) as never,
		});
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, execute: failBeforeFetch });
		await h.start();
		await h.compact([fresh.message], fresh.id);
		expect(gateway.bodies).toHaveLength(0);
		const summarize = decisions(branch).filter((d) => d.path === "summarize");
		expect(summarize).toHaveLength(1);
		expect(summarize[0]).toMatchObject({ beta: false });
		expect(summarize[0]).toMatchObject({ decision: "declined", reason: "not-sent" });
	});
});

// ── Raw provider id ─────────────────────────────────────────────────────
test("guard: a padded msg_ id is not made valid by trimming", async () => {
	const u1 = userEntry("first");
	const kept = userEntry("kept");
	const managed: Entry[] = [u1, kept];
	gateway.replies.push({ id: " msg_padded ", block: block("Padded.") });
	const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch: managed });
	await h.start();
	const result = await h.compact([u1.message], kept.id);
	expect(gateway.bodies).toHaveLength(1);
	expect(result?.compaction).toBeUndefined();
	expect(compactions(managed)).toHaveLength(0);

	const plain: Entry[] = [u1, kept];
	gateway.replies.push({ id: " msg_padded ", block: block("Padded.") });
	const u = open({ broker: "https://dev1.example.net", mask: "unmanaged", branch: plain });
	const unmanaged = await u.compact([u1.message], kept.id);
	expect(unmanaged?.compaction?.details.compactResponseId).toBeUndefined();
});

// ── F2: cold tool declarations ──────────────────────────────────────────
describe("F2: a summary with tool history needs this process's current declarations", () => {
	const definitions = [
		{ name: "read", description: "Read a file", parameters: { type: "object", properties: { path: { type: "string" } } }, exposure: "direct", sourceInfo: { path: "/launch/read" } },
		{ name: "bash", description: "Run a command", parameters: { type: "object" }, exposure: "direct", sourceInfo: { path: "/launch/bash" } },
	];
	const active = ["read", "bash"];
	const tools = { active, all: definitions };
	const wireTools = [
		{ name: "read", description: "Read a file", input_schema: { type: "object", properties: { path: { type: "string" } }, required: [] } },
		{ name: "bash", description: "Run a command", input_schema: { type: "object", properties: {}, required: [] } },
	];

	function toolSession() {
		const u1 = userEntry("look at x");
		const [call, result] = toolTurn("read");
		const kept = userEntry("kept");
		return { branch: [u1, call!, result!, kept] as Entry[], summarize: [u1.message, call!.message, result!.message], kept };
	}

	/** Launch 1 makes one live request with `declared`, then the process ends. */
	async function earlierLaunch(branch: Entry[], declared: unknown[]) {
		const l1 = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools });
		await l1.start();
		await l1.request({ ...piRequest("x"), messages: [{ role: "user", content: [{ type: "text", text: "look at x" }] }], tools: declared });
		await l1.stop();
	}

	async function coldCompact(branch: Entry[], summarize: unknown[], kept: Entry) {
		const l2 = open({ broker: BROKER_Z, binding: bindingFor(BROKER_Z, TAG_A), branch, tools });
		await l2.start();
		const outcome = await l2.compact(summarize, kept.id);
		return { outcome, fallbackCalls: l2.fallbackCalls };
	}

	test("RED F2a (66927b80: the earlier launch's declarations are sent): a cold managed summary cancels", async () => {
		// Same active names and definitions, but Pi's projection (hooks, overrides)
		// is not visible to pbc before a live request, so nothing proves it is unchanged.
		const { branch, summarize, kept } = toolSession();
		await earlierLaunch(branch, wireTools);
		const { outcome, fallbackCalls } = await coldCompact(branch, summarize, kept);
		expect(gateway.bodies).toHaveLength(0);
		expect(outcome?.cancel).toBe(true);
		expect(fallbackCalls).toHaveLength(0);
		expect(compactions(branch)).toHaveLength(0);
	});

	test("RED F2b (66927b80: sent with tools omitted): an empty earlier declaration list does not stand for the tools", async () => {
		const { branch, summarize, kept } = toolSession();
		await earlierLaunch(branch, []);
		await coldCompact(branch, summarize, kept);
		expect(gateway.bodies).toHaveLength(0);
	});

	test("RED F2c (66927b80: sent without `read`): an earlier declaration list missing a used tool is not sent", async () => {
		const { branch, summarize, kept } = toolSession();
		await earlierLaunch(branch, wireTools.filter((tool) => tool.name !== "read"));
		await coldCompact(branch, summarize, kept);
		expect(gateway.bodies).toHaveLength(0);
	});

	test("RED G2a (26dca55b: sent without `read`): live declarations that lack a used tool are not sent; managed cancels", async () => {
		const { branch, summarize, kept } = toolSession();
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools });
		await h.start();
		await h.request({ ...piRequest("x"), tools: wireTools.filter((tool) => tool.name !== "read") });
		const outcome = await h.compact(summarize, kept.id);
		expect(gateway.bodies).toHaveLength(0);
		expect(outcome?.cancel).toBe(true);
		expect(h.fallbackCalls).toHaveLength(0);
		expect(compactions(branch)).toHaveLength(0);
	});

	test("RED G2b (26dca55b: sent with a schema-less `read`): a used tool declared without an input schema is not sent", async () => {
		const { branch, summarize, kept } = toolSession();
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools });
		await h.start();
		await h.request({ ...piRequest("x"), tools: [{ name: "read" }, wireTools[1]] });
		const outcome = await h.compact(summarize, kept.id);
		expect(gateway.bodies).toHaveLength(0);
		expect(outcome?.cancel).toBe(true);
	});

	test("RED G2c (26dca55b: sent without `read`): unmanaged, incomplete live declarations fall back", async () => {
		const { branch, summarize, kept } = toolSession();
		const h = open({ broker: "https://dev1.example.net", mask: "unmanaged", branch, tools });
		await h.request({ ...piRequest("x"), tools: wireTools.filter((tool) => tool.name !== "read") });
		const outcome = await h.compact(summarize, kept.id);
		expect(gateway.bodies).toHaveLength(0);
		// The fallback is Pi's own method on masked clones (stubbed here, it writes nothing): never Pi's default.
		expect(outcome?.cancel).toBe(true);
		expect(h.fallbackCalls).toHaveLength(1);
	});

	test("guard: live declarations that cover the history are sent with the summary", async () => {
		const { branch, summarize, kept } = toolSession();
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools });
		await h.start();
		await h.request({ ...piRequest("x"), tools: wireTools });
		await h.compact(summarize, kept.id);
		expect(gateway.bodies).toHaveLength(1);
		expect(gateway.bodies[0]!.tools).toEqual(wireTools);
		expect(compactions(branch)).toHaveLength(1);
	});

	test("RED G1 (26dca55b: session A cancels): another session's live request does not displace this session's declarations", async () => {
		const a = toolSession();
		const b = toolSession();
		const sessionA = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch: a.branch, tools, session: "session-a" });
		const sessionB = open({ broker: BROKER_Y, binding: bindingFor(BROKER_Y, TAG_A), branch: b.branch, tools, session: "session-b" });
		await sessionA.start();
		await sessionB.start();
		await sessionA.request({ ...piRequest("x"), tools: wireTools });
		await sessionB.request({ ...piRequest("x"), tools: wireTools.filter((tool) => tool.name !== "read") });
		const outcome = await sessionA.compact(a.summarize, a.kept.id);
		expect(outcome?.cancel).toBeUndefined();
		expect(gateway.bodies).toHaveLength(1);
		expect(gateway.bodies[0]!.tools).toEqual(wireTools);
	});

	test("RED F2d (66927b80: sent with tools omitted): a live request with an empty tools list does not stand for the tools", async () => {
		const { branch, summarize, kept } = toolSession();
		const h = open({ broker: BROKER_X, binding: bindingFor(BROKER_X, TAG_A), branch, tools });
		await h.start();
		await h.request({ ...piRequest("x"), tools: [] });
		const outcome = await h.compact(summarize, kept.id);
		expect(gateway.bodies).toHaveLength(0);
		expect(outcome?.cancel).toBe(true);
	});
});
