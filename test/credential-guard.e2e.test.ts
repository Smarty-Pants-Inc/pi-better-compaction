import { describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";

/*
 * End to end: a real Pi in RPC mode loads this package and, optionally, a masking extension
 * (test/fixtures/mask-guard-extension.ts). The only stand-in is the model endpoint: a local
 * server that answers like an OpenAI Responses server and records every request body.
 */
const packageDir = path.resolve(import.meta.dir, "..");
const piCli = path.join(packageDir, "node_modules", "@earendil-works", "pi-coding-agent", "dist", "cli.js");
const guardExtension = path.join(import.meta.dir, "fixtures", "mask-guard-extension.ts");

type Recorded = { url: string; kind: "compact-endpoint" | "compact-stream" | "compaction-model" | "turn"; body: unknown };
type RpcMessage = Record<string, unknown> & { type?: string; id?: string };

const secret = () =>
	`SECRET-${[...randomBytes(24)].map((b) => "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"[b % 62]).join("")}`;

const usage = { input_tokens: 100, output_tokens: 10, total_tokens: 110, input_tokens_details: { cached_tokens: 0 } };

function writeEvents(res: ServerResponse, events: Array<Record<string, unknown>>) {
	res.writeHead(200, { "content-type": "text/event-stream" });
	for (const event of events) res.write(`event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`);
	res.end();
}

async function startRecorder() {
	const recorded: Recorded[] = [];
	let n = 0;
	const server = createServer((req, res) => {
		let raw = "";
		req.on("data", (chunk) => (raw += chunk));
		req.on("end", () => {
			const body = JSON.parse(raw) as { model?: string; input?: Array<{ type?: string }> };
			const id = `resp_${++n}`;
			const kind: Recorded["kind"] = req.url?.endsWith("/responses/compact") ? "compact-endpoint"
				: body.input?.some((item) => item?.type === "compaction_trigger") ? "compact-stream"
				: body.model === "recorder-summary" ? "compaction-model"
				: "turn";
			recorded.push({ url: req.url ?? "", kind, body });
			const compaction = { type: "compaction", id: `cmp_${n}`, encrypted_content: `opaque-${n}` };
			if (kind === "compact-endpoint") {
				res.writeHead(200, { "content-type": "application/json" });
				res.end(JSON.stringify({ id, created_at: 1, output: [compaction] }));
				return;
			}
			if (kind === "compact-stream") {
				writeEvents(res, [
					{ type: "response.created", response: { id, status: "in_progress", output: [] } },
					{ type: "response.output_item.done", output_index: 0, item: compaction },
					{ type: "response.completed", response: { id, status: "completed", created_at: 1, output: [compaction], usage } },
				]);
				return;
			}
			const text = kind === "compaction-model" ? "## Goal\nA summary." : "Noted.";
			const item = { type: "message", id: `msg_${n}`, role: "assistant", status: "completed", content: [{ type: "output_text", text, annotations: [] }] };
			writeEvents(res, [
				{ type: "response.created", response: { id, status: "in_progress", output: [] } },
				{ type: "response.output_item.added", output_index: 0, item: { ...item, status: "in_progress", content: [] } },
				{ type: "response.content_part.added", output_index: 0, item_id: item.id, content_index: 0, part: { type: "output_text", text: "" } },
				{ type: "response.output_text.delta", output_index: 0, item_id: item.id, content_index: 0, delta: text },
				{ type: "response.output_item.done", output_index: 0, item },
				{ type: "response.completed", response: { id, status: "completed", created_at: 1, output: [item], usage } },
			]);
		});
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	return { recorded, port: (server.address() as AddressInfo).port, close: () => server.close() };
}

/** Two pastes, each followed by another prompt and a /compact, in one real Pi session. */
async function runSession(options: { guard: boolean; config: Record<string, unknown> }) {
	const recorder = await startRecorder();
	const home = mkdtempSync(path.join(os.tmpdir(), "pbc-guard-e2e-"));
	const agentDir = path.join(home, ".pi", "agent");
	mkdirSync(path.join(agentDir, "extensions", "pi-better-compaction"), { recursive: true });
	const model = (id: string) => ({
		id, name: id, reasoning: false, input: ["text"], contextWindow: 200000, maxTokens: 4096,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	});
	writeFileSync(path.join(agentDir, "models.json"), JSON.stringify({
		providers: {
			recorder: {
				baseUrl: `http://127.0.0.1:${recorder.port}/api`, api: "openai-responses", apiKey: "test-key",
				models: [model("recorder-model"), model("recorder-summary")],
			},
		},
	}));
	writeFileSync(path.join(agentDir, "settings.json"), JSON.stringify({ compaction: { enabled: false, keepRecentTokens: 1 } }));
	writeFileSync(path.join(agentDir, "extensions", "pi-better-compaction", "config.json"), JSON.stringify(options.config));

	const env: Record<string, string | undefined> = { ...process.env, HOME: home, PI_OFFLINE: "1" };
	delete env.PI_CODING_AGENT_DIR;
	const args = [piCli, "--mode", "rpc", "--offline", "--no-extensions", "--no-skills", "--no-prompt-templates",
		...(options.guard ? ["-e", guardExtension] : []), "-e", packageDir, "--provider", "recorder", "--model", "recorder-model"];
	const child = spawn("node", args, { env, cwd: home, stdio: ["pipe", "pipe", "pipe"] });
	let stderr = "";
	child.stderr.on("data", (chunk) => (stderr += String(chunk)));
	const messages: RpcMessage[] = [];
	const waiters: Array<{ match: (m: RpcMessage) => boolean; resolve: (m: RpcMessage) => void }> = [];
	createInterface({ input: child.stdout }).on("line", (line) => {
		let message: RpcMessage;
		try {
			message = JSON.parse(line) as RpcMessage;
		} catch {
			return;
		}
		messages.push(message);
		for (const waiter of [...waiters]) {
			if (!waiter.match(message)) continue;
			waiters.splice(waiters.indexOf(waiter), 1);
			waiter.resolve(message);
		}
	});
	const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));
	const waitFor = (match: (m: RpcMessage) => boolean, what: string) => Promise.race([
		new Promise<RpcMessage>((resolve) => waiters.push({ match, resolve })),
		exited.then((code): never => {
			throw new Error(`pi exited (${code}) while waiting for ${what}: ${stderr}`);
		}),
	]);
	let ids = 0;
	const send = (command: Record<string, unknown>) => {
		const id = `c${++ids}`;
		const reply = waitFor((m) => m.type === "response" && m.id === id, String(command.type));
		child.stdin.write(`${JSON.stringify({ ...command, id })}\n`);
		return reply;
	};
	const prompt = async (message: string) => {
		const settled = waitFor((m) => m.type === "agent_settled", "agent_settled");
		expect((await send({ type: "prompt", message })).success).toBe(true);
		await settled;
	};

	const first = secret();
	const second = secret();
	const compactions: RpcMessage[] = [];
	try {
		await prompt(`Keep this for the deploy: ${first} thanks.`);
		await prompt("What is the next step?");
		compactions.push(await send({ type: "compact" }));
		await prompt(`And this one for staging: ${second}.`);
		await prompt("And after that?");
		compactions.push(await send({ type: "compact" }));
	} finally {
		child.stdin.end();
		child.kill("SIGTERM");
		await exited;
		recorder.close();
		rmSync(home, { recursive: true, force: true });
	}
	const notices = messages
		.filter((m) => m.type === "extension_ui_request" && m.method === "notify")
		.map((m) => String(m.message));
	return { recorded: recorder.recorded, compactions, notices, secrets: [first, second] };
}

const text = (value: unknown) => JSON.stringify(value);

describe("credential guard, end to end with a real Pi", () => {
	const paths = [
		{ name: "compact endpoint", config: { compactionVersion: "v1" }, kind: "compact-endpoint" },
		{ name: "streamed compaction", config: { compactionVersion: "v2" }, kind: "compact-stream" },
		{
			name: "configured compaction model",
			config: { responsesCompactApis: [], compactionModel: "recorder/recorder-summary" },
			kind: "compaction-model",
		},
	] as const;

	for (const { name, config, kind } of paths) {
		test(`${name}: a pasted secret masked by the guard never reaches the compaction request`, async () => {
			const run = await runSession({ guard: true, config });

			expect(run.compactions.map((c) => c.success)).toEqual([true, true]);
			const compactionRequests = run.recorded.filter((r) => r.kind === kind);
			expect(compactionRequests.length).toBeGreaterThanOrEqual(2);
			expect(text(compactionRequests[0]!.body)).toContain("[withheld]");
			for (const request of run.recorded) {
				for (const value of run.secrets) expect(text(request.body)).not.toContain(value);
			}
			// Turns after a compaction still reach the model: the replay check reads masked clones too.
			const afterFirst = run.recorded.slice(run.recorded.indexOf(compactionRequests[0]!) + 1);
			expect(afterFirst.some((r) => r.kind === "turn" && text(r.body).includes("[withheld]"))).toBe(true);
			expect(run.notices.filter((n) => n.includes("Request blocked"))).toEqual([]);
		}, 60_000);
	}

	test("without a masking hook nothing is sent and nothing is compacted: Pi's own compaction would send the raw history", async () => {
		const run = await runSession({ guard: false, config: { compactionVersion: "v2" } });

		// Before: Pi compacted on its own, sending the unmasked history to the model.
		expect(run.compactions.map((c) => c.success)).toEqual([false, false]);
		expect(run.recorded.filter((r) => r.kind !== "turn")).toEqual([]);
		expect(run.notices.some((n) => n.includes("no masking hook answered credential-guard:mask:1"))).toBe(true);
	}, 60_000);
});
