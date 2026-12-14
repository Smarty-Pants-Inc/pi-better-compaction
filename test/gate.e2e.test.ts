import { describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { zstdDecompressSync } from "node:zlib";
import { estimateInput } from "../src/fitting-prefix";
import { NATIVE_COMPACTION_STRATEGY_V2 } from "../src/types";

/*
 * End to end: a real Pi in RPC mode loads this package and compacts a branch that has no native
 * checkpoint. Pi's own result handling (agent-session's compaction path) decides what is appended:
 * a returned compaction, a cancel, or, for anything else, Pi's default summary. The only stand-in
 * is the model endpoint, a local server that answers like a Responses server over HTTP and, for
 * the Codex route, over WebSocket, and records every request.
 */
const packageDir = path.resolve(import.meta.dir, "..");
const piCli = path.join(packageDir, "node_modules", "@earendil-works", "pi-coding-agent", "dist", "cli.js");
// A masking extension, as installed beside this package; this line sends only its clones.
const guardExtension = path.join(import.meta.dir, "fixtures", "mask-guard-extension.ts");

type Kind = "turn" | "summary" | "native";
type Recorded = { kind: Kind; transport: "http" | "websocket"; url: string; body: Record<string, unknown> };
type Item = Record<string, unknown>;
type Script = {
	/** Pi's summary request: summary text or the provider's refusal content. */
	summary?: { text: string } | { refusal: string };
	/** The native compaction request: a compaction item, or an HTTP 400. */
	native?: "ok" | "fail";
	/** Reported input usage: about four characters per token, or a small fixed count. */
	usage?: "measured" | "fixed";
	/** Output items for a turn request; a text reply when undefined. */
	turn?: (body: Record<string, unknown>, index: number) => Item[] | undefined;
};

// Usage as a provider reports it: about four characters per input token.
const usageFor = (body: Record<string, unknown>, fixed = false) => {
	const input = fixed ? 100 : Math.ceil(JSON.stringify(body.input ?? []).length / 4);
	return { input_tokens: input, output_tokens: 10, total_tokens: input + 10, input_tokens_details: { cached_tokens: 0 } };
};

function responseEvents(id: string, items: Item[], usage: Item): Item[] {
	const events: Item[] = [{ type: "response.created", response: { id, status: "in_progress", output: [] } }];
	items.forEach((item, index) => {
		if (item.type === "message") {
			events.push({ type: "response.output_item.added", output_index: index, item: { ...item, status: "in_progress", content: [] } });
			for (const part of item.content as Item[]) {
				events.push(part.type === "refusal"
					? { type: "response.refusal.delta", output_index: index, item_id: item.id, content_index: 0, delta: part.refusal }
					: { type: "response.output_text.delta", output_index: index, item_id: item.id, content_index: 0, delta: part.text });
			}
		} else if (item.type === "function_call") {
			events.push({ type: "response.output_item.added", output_index: index, item: { ...item, arguments: "" } });
			events.push({ type: "response.function_call_arguments.done", output_index: index, item_id: item.id, arguments: item.arguments });
		}
		events.push({ type: "response.output_item.done", output_index: index, item });
	});
	events.push({ type: "response.completed", response: { id, status: "completed", created_at: 1, output: items, usage } });
	return events;
}

const message = (id: string, part: Item): Item => ({ type: "message", id, role: "assistant", status: "completed", content: [part] });
const text = (value: string): Item => ({ type: "output_text", text: value, annotations: [] });

function startServer(script: Script) {
	const recorded: Recorded[] = [];
	let n = 0;
	let turns = 0;
	const classify = (body: Record<string, unknown>): Kind =>
		(body.input as Item[] | undefined)?.some(item => item?.type === "compaction_trigger") ? "native"
			: JSON.stringify(body).includes("<conversation>") ? "summary"
			: "turn";
	const answer = (kind: Kind, body: Record<string, unknown>): { error: string } | { events: Item[] } => {
		const id = `resp_${++n}`;
		if (kind === "native") {
			if (script.native === "fail") return { error: "native compaction is unavailable" };
			return { events: responseEvents(id, [{ type: "compaction", id: `cmp_${n}`, encrypted_content: `opaque-${n}` }], usageFor(body, script.usage === "fixed")) };
		}
		if (kind === "summary") {
			const reply = script.summary ?? { text: "## Goal\nPi's summary." };
			return { events: responseEvents(id, [message(`msg_${n}`, "refusal" in reply
				? { type: "refusal", refusal: reply.refusal }
				: text(reply.text))], usageFor(body, script.usage === "fixed")) };
		}
		return { events: responseEvents(id, script.turn?.(body, turns++) ?? [message(`msg_${n}`, text("Noted."))], usageFor(body, script.usage === "fixed")) };
	};
	const server = Bun.serve({
		port: 0,
		hostname: "127.0.0.1",
		async fetch(request, srv) {
			const url = new URL(request.url).pathname;
			if (request.headers.get("upgrade")?.toLowerCase() === "websocket") {
				return srv.upgrade(request, { data: { url } }) ? undefined : new Response("upgrade failed", { status: 400 });
			}
			let raw = new Uint8Array(await request.arrayBuffer());
			if (request.headers.get("content-encoding") === "zstd") raw = new Uint8Array(zstdDecompressSync(raw));
			const body = JSON.parse(new TextDecoder().decode(raw)) as Record<string, unknown>;
			const kind = classify(body);
			recorded.push({ kind, transport: "http", url, body });
			const out = answer(kind, body);
			if ("error" in out) return Response.json({ error: { message: out.error } }, { status: 400 });
			return new Response(out.events.map(event => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(""),
				{ headers: { "content-type": "text/event-stream" } });
		},
		websocket: {
			message(ws, data) {
				const body = JSON.parse(String(data)) as Record<string, unknown>;
				const kind = classify(body);
				recorded.push({ kind, transport: "websocket", url: (ws.data as { url: string }).url, body });
				const out = answer(kind, body);
				if ("error" in out) ws.send(JSON.stringify({ type: "error", code: "unavailable", message: out.error }));
				else for (const event of out.events) ws.send(JSON.stringify(event));
			},
		},
	});
	return { recorded, port: server.port, stop: () => server.stop(true) };
}

type RpcMessage = Record<string, unknown> & { type?: string; id?: string };

// A Codex access token carries the ChatGPT account id; this one is a placeholder for the local server.
const codexToken = () => {
	const part = (value: object) => Buffer.from(JSON.stringify(value)).toString("base64url");
	return `${part({ alg: "none" })}.${part({ "https://api.openai.com/auth": { chatgpt_account_id: "acct_local" } })}.sig`;
};

type Route = "recorder" | "openai" | "codex";
type Setup = {
	route: Route;
	script: Script;
	contextWindow: number;
	compaction: Record<string, unknown>;
	config?: Record<string, unknown>;
	files?: Record<string, string>;
	/** Load the masking extension (default true). */
	guard?: boolean;
};

/** A real Pi session against the local server; the caller drives it and then reads what was recorded. */
async function startPi(setup: Setup) {
	const server = startServer(setup.script);
	const home = mkdtempSync(path.join(os.tmpdir(), "pbc-gate-e2e-"));
	const agentDir = path.join(home, ".pi", "agent");
	const work = path.join(home, "work");
	mkdirSync(path.join(agentDir, "extensions", "pi-better-compaction"), { recursive: true });
	mkdirSync(work, { recursive: true });
	for (const [name, content] of Object.entries(setup.files ?? {})) writeFileSync(path.join(work, name), content);
	const model = { id: "gate-model", name: "gate-model", reasoning: false, input: ["text"], contextWindow: setup.contextWindow,
		maxTokens: 8192, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } };
	const base = `http://127.0.0.1:${server.port}`;
	// A second model on the same route, for a configured compactionModel.
	const models = [model, { ...model, id: "gate-summary", name: "gate-summary" }];
	const provider = setup.route === "codex"
		? { baseUrl: base, api: "openai-codex-responses", apiKey: codexToken(), models }
		: { baseUrl: `${base}/v1`, api: "openai-responses", apiKey: "test-key", models };
	writeFileSync(path.join(agentDir, "models.json"), JSON.stringify({ providers: { [setup.route]: provider } }));
	const settingsPath = path.join(agentDir, "settings.json");
	const writeSettings = (compaction: Record<string, unknown>) =>
		writeFileSync(settingsPath, JSON.stringify({ compaction: { enabled: false, ...compaction } }));
	writeSettings(setup.compaction);
	writeFileSync(path.join(agentDir, "extensions", "pi-better-compaction", "config.json"),
		JSON.stringify({ responsesNativeNewChains: false, ...setup.config }));

	// Pi reads keys from models.json; keep host credentials out of the child.
	const env: Record<string, string | undefined> = { HOME: home, PATH: process.env.PATH, PI_OFFLINE: "1" };
	const args = [piCli, "--mode", "rpc", "--offline", "--no-extensions", "--no-skills", "--no-prompt-templates",
		...(setup.guard === false ? [] : ["-e", guardExtension]), "-e", packageDir, "--provider", setup.route, "--model", model.id];
	const child = spawn("node", args, { env, cwd: work, stdio: ["pipe", "pipe", "pipe"] });
	let stderr = "";
	child.stderr.on("data", chunk => (stderr += String(chunk)));
	const messages: RpcMessage[] = [];
	const waiters: Array<{ match: (m: RpcMessage) => boolean; resolve: (m: RpcMessage) => void }> = [];
	createInterface({ input: child.stdout }).on("line", line => {
		let parsed: RpcMessage;
		try {
			parsed = JSON.parse(line) as RpcMessage;
		} catch {
			return;
		}
		messages.push(parsed);
		for (const waiter of [...waiters]) {
			if (!waiter.match(parsed)) continue;
			waiters.splice(waiters.indexOf(waiter), 1);
			waiter.resolve(parsed);
		}
	});
	const exited = new Promise<number | null>(resolve => child.on("exit", resolve));
	const waitFor = (match: (m: RpcMessage) => boolean, what: string) => Promise.race([
		new Promise<RpcMessage>(resolve => waiters.push({ match, resolve })),
		exited.then((code): never => {
			throw new Error(`pi exited (${code}) while waiting for ${what}: ${stderr}`);
		}),
	]);
	let ids = 0;
	const send = (command: Record<string, unknown>) => {
		const id = `c${++ids}`;
		const reply = waitFor(m => m.type === "response" && m.id === id, String(command.type));
		child.stdin.write(`${JSON.stringify({ ...command, id })}\n`);
		return reply;
	};
	return {
		recorded: server.recorded,
		messages,
		writeSettings,
		modelKey: `${setup.route}/${model.id}`,
		async prompt(value: string) {
			const settled = waitFor(m => m.type === "agent_settled", "agent_settled");
			expect((await send({ type: "prompt", message: value })).success).toBe(true);
			await settled;
		},
		compact: () => send({ type: "compact" }) as Promise<RpcMessage & { success: boolean; error?: string; data?: { summary: string; details?: { strategy?: string; compactedWindow?: unknown[] } } }>,
		notices: () => messages.filter(m => m.type === "extension_ui_request" && m.method === "notify").map(m => String(m.message)),
		async close() {
			child.stdin.end();
			child.kill("SIGTERM");
			await exited;
			server.stop();
			rmSync(home, { recursive: true, force: true });
		},
	};
}

const kinds = (recorded: Recorded[], kind: Kind) => recorded.filter(r => r.kind === kind);
type Compacted = Awaited<ReturnType<Awaited<ReturnType<typeof startPi>>["compact"]>>;
/** What compaction sent (request kinds after the turns, over which transport) and what Pi did with it. */
const story = (recorded: Recorded[], result: Compacted) => ({
	requests: recorded.filter(r => r.kind !== "turn").map(r => `${r.kind}/${r.transport}`),
	success: result.success,
	cancelled: !result.success && String(result.error).includes("cancelled"),
	strategy: result.data?.details?.strategy,
	summary: result.data?.details?.strategy ? undefined : result.data?.summary,
});
const prose = (chars: number) => "The review covered the plan, the risks and the open questions in plain words. ".repeat(Math.ceil(chars / 79)).slice(0, chars);

// Pi's summary request would leave its summary too little output: window 32,000, reserve 16,384, ~60,000 characters to summarize.
const S1 = { contextWindow: 32_000, compaction: { keepRecentTokens: 1, reserveTokens: 16_384 } };
async function unsafeOutputRoom(pi: Awaited<ReturnType<typeof startPi>>) {
	await pi.prompt(`Background for the task: ${prose(60_000)}`);
	await pi.prompt("What is the next step?");
}

// A kept `read` result. Pi keeps the turn that read it (keepRecentTokens) and summarizes the turn before.
const BIG_FILE = Array.from({ length: 400 }, (_, i) => `line ${String(i).padStart(4, "0")} ${"x".repeat(89)}`).join("\n");
const KEPT = { contextWindow: 200_000, compaction: { keepRecentTokens: 11_000, reserveTokens: 190_000 } };
const readBigFile = (_body: Record<string, unknown>, index: number): Item[] | undefined => index === 1
	? [{ type: "function_call", id: "fc_read", call_id: "call_read", name: "read", arguments: JSON.stringify({ path: "big.txt" }), status: "completed" }]
	: undefined;
async function keptReadResult(pi: Awaited<ReturnType<typeof startPi>>) {
	await pi.prompt("Remember the release marker AMBER-7.");
	await pi.prompt(`Read big.txt. Context for the read: ${prose(8_000)}`);
}

describe("the gate's native decision, end to end with a real Pi", () => {
	// (A) After a preflight rejection, a failed native attempt must not hand Pi the summary the gate ruled out.
	for (const route of ["recorder", "openai"] as const) {
		test(`${route}: unsafe output room and a failed native attempt cancel the compaction`, async () => {
			const pi = await startPi({ route, script: { native: "fail" }, ...S1 });
			try {
				await unsafeOutputRoom(pi);
				const result = await pi.compact();
				expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
			} finally {
				await pi.close();
			}
		}, 60_000);

		test(`${route}: an oversized kept result and a failed native attempt cancel the compaction`, async () => {
			// With a small reported usage, native compaction sends the whole input in one request, so its
			// failure is an ordinary native failure rather than the split path's input boundary.
			const pi = await startPi({ route, script: { native: "fail", turn: readBigFile, usage: "fixed" }, files: { "big.txt": BIG_FILE }, ...KEPT });
			try {
				await keptReadResult(pi);
				pi.writeSettings({ ...KEPT.compaction, modelOverrides: { [pi.modelKey]: { inputLimit: 10_000 } } });
				const result = await pi.compact();
				expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
			} finally {
				await pi.close();
			}
		}, 60_000);
	}

	test("unsafe output room and a failed native attempt cancel the compaction; a configured compactionModel does not stand in", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "fail" }, ...S1, config: { compactionModel: "recorder/gate-summary" } });
		try {
			await unsafeOutputRoom(pi);
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);

	test("a refused summary and a failed native attempt cancel the compaction", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "fail", summary: { refusal: "I can't help with that." } },
			contextWindow: 200_000, compaction: { keepRecentTokens: 1 } });
		try {
			await pi.prompt("Remember the release marker AMBER-7.");
			await pi.prompt("What is the next step?");
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "native/http"], success: false, cancelled: true, strategy: undefined, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (B) Codex tries WebSocket first; the summary must travel where its refusal can be seen.
	test("codex: a refused summary is seen and the branch compacts natively", async () => {
		const pi = await startPi({ route: "codex", script: { native: "ok", summary: { refusal: "I can't help with that." } },
			contextWindow: 200_000, compaction: { keepRecentTokens: 1 } });
		try {
			await pi.prompt("Remember the release marker AMBER-7.");
			await pi.prompt("What is the next step?");
			expect(pi.recorded.some(r => r.kind === "turn" && r.transport === "websocket")).toBe(true);
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http", "native/http"], success: true, cancelled: false, strategy: NATIVE_COMPACTION_STRATEGY_V2, summary: undefined });
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (D) Without a masking hook's answer the extension sends nothing; on a safe branch Pi compacts on its own.
	test("no masking hook: the extension sends no summary request and Pi compacts on its own", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "ok" }, contextWindow: 200_000, compaction: { keepRecentTokens: 1 }, guard: false });
		try {
			await pi.prompt("Remember the release marker AMBER-7.");
			await pi.prompt("What is the next step?");
			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["summary/http"], success: true, cancelled: false, strategy: undefined,
				summary: expect.stringContaining("Pi's summary.") });
			expect(pi.notices().filter(n => n.includes("no masking hook answered"))).toHaveLength(1);
		} finally {
			await pi.close();
		}
	}, 60_000);

	// (C) The spill check sizes a kept result with the native request's frame, cached tool schemas included.
	test("a kept result that crosses the limit only with the cached tools compacts natively and spills", async () => {
		const pi = await startPi({ route: "recorder", script: { native: "ok", turn: readBigFile }, files: { "big.txt": BIG_FILE }, ...KEPT });
		try {
			await keptReadResult(pi);
			// Size the limit from Pi's own last request: the read result fits beside the bare frame, not beside the tools.
			const last = kinds(pi.recorded, "turn").at(-1)!.body;
			const input = last.input as Item[];
			const output = input.find(item => item.type === "function_call_output")!;
			const system = input.find(item => item.role === "developer" || item.role === "system");
			const instructions = typeof last.instructions === "string" ? last.instructions : String(system?.content ?? "");
			const bare = { model: last.model, input: [{ type: "compaction_trigger" }], instructions, stream: true, store: false };
			const extras = Object.fromEntries(["tools", "parallel_tool_calls", "reasoning", "service_tier", "prompt_cache_key", "text"]
				.filter(key => last[key] !== undefined).map(key => [key, last[key]]));
			const item = estimateInput(output);
			const without = estimateInput(bare);
			const withTools = estimateInput({ ...bare, ...extras });
			expect(withTools - without).toBeGreaterThan(400);
			const limit = item + without + Math.floor((withTools - without) / 2);
			pi.writeSettings({ ...KEPT.compaction, modelOverrides: { [pi.modelKey]: { inputLimit: limit } } });

			const result = await pi.compact();
			expect(story(pi.recorded, result)).toEqual({ requests: ["native/http"], success: true, cancelled: false, strategy: NATIVE_COMPACTION_STRATEGY_V2, summary: undefined });
			// The raw result is gone from the window that replaces the conversation; the spill file holds it.
			const window = JSON.stringify(result.data?.details?.compactedWindow);
			expect(window).toContain("Full output saved to");
			expect(window).not.toContain("line 0399");
		} finally {
			await pi.close();
		}
	}, 60_000);
});
