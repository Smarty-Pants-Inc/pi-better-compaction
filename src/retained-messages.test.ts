import { describe, expect, test } from "bun:test";
import {
	buildRetainedMessages,
	estimateItemTokens,
	isRetainedItem,
	MAX_SINGLE_ITEM_TOKENS,
	PI_COMPACTION_SUMMARY_PREFIX,
	RETAINED_MESSAGE_TOKEN_BUDGET,
	selectRetainedMessages,
} from "./retained-messages";

describe("isRetainedItem", () => {
	test("retains user, developer, and system roles", () => {
		expect(isRetainedItem({ role: "user", content: "hi" })).toBe(true);
		expect(isRetainedItem({ role: "developer", content: "instruction" })).toBe(true);
		expect(isRetainedItem({ role: "system", content: "system prompt" })).toBe(true);
	});

	test("excludes assistant and function_call roles", () => {
		expect(isRetainedItem({ role: "assistant", content: "answer" })).toBe(false);
		expect(isRetainedItem({ type: "function_call", name: "read" })).toBe(false);
		expect(isRetainedItem({ type: "function_call_output", output: "result" })).toBe(false);
	});

	test("excludes compaction and reasoning items", () => {
		expect(isRetainedItem({ type: "compaction", encrypted_content: "blob" })).toBe(false);
		expect(isRetainedItem({ type: "reasoning", content: "thinking" })).toBe(false);
	});

	test("excludes non-object values", () => {
		expect(isRetainedItem(null)).toBe(false);
		expect(isRetainedItem(undefined)).toBe(false);
		expect(isRetainedItem("string")).toBe(false);
		expect(isRetainedItem(42)).toBe(false);
		expect(isRetainedItem([{ role: "user" }])).toBe(false);
	});

	test("excludes objects without a string role", () => {
		expect(isRetainedItem({})).toBe(false);
		expect(isRetainedItem({ role: 42 })).toBe(false);
		expect(isRetainedItem({ role: null })).toBe(false);
	});
});

describe("estimateItemTokens", () => {
	test("estimates based on JSON string length / 4", () => {
		const item = { role: "user", content: "hello world" };
		const json = JSON.stringify(item);
		expect(estimateItemTokens(item)).toBe(Math.ceil(json.length / 4));
	});

	test("returns 0 for circular references", () => {
		const circular: Record<string, unknown> = {};
		circular.self = circular;
		expect(estimateItemTokens(circular)).toBe(0);
	});

	test("handles simple values", () => {
		expect(estimateItemTokens("hello")).toBeGreaterThan(0);
		expect(estimateItemTokens(42)).toBeGreaterThan(0);
		expect(estimateItemTokens(null)).toBeGreaterThan(0);
	});
});

describe("buildRetainedMessages", () => {
	function userItem(text: string) {
		return { role: "user", content: [{ type: "input_text", text }] };
	}

	function developerItem(text: string) {
		return { role: "developer", content: [{ type: "input_text", text }] };
	}

	function assistantItem(text: string) {
		return {
			type: "message",
			role: "assistant",
			status: "completed",
			content: [{ type: "output_text", text }],
		};
	}

	function functionCallItem(name: string) {
		return { type: "function_call", name, arguments: "{}" };
	}

	function functionCallOutputItem(output: string) {
		return { type: "function_call_output", output };
	}

	test("returns only user/developer/system items from a mixed input", () => {
		const input = [
			developerItem("system instruction"),
			userItem("hello"),
			assistantItem("reply"),
			functionCallItem("read"),
			functionCallOutputItem("file content"),
			userItem("follow-up"),
		];

		const result = buildRetainedMessages(input, 100_000);
		expect(result).toHaveLength(3);
		expect(result[0]).toEqual(developerItem("system instruction"));
		expect(result[1]).toEqual(userItem("hello"));
		expect(result[2]).toEqual(userItem("follow-up"));
	});

	test("returns items in chronological order (newest-first selection, reversed output)", () => {
		const input = [
			userItem("first"),
			userItem("second"),
			userItem("third"),
		];

		// With a tight budget that fits only 2 items, the 2 most recent should be kept.
		const singleItemTokens = estimateItemTokens(userItem("first"));
		const budget = singleItemTokens * 2 + 1; // fits exactly 2
		const result = buildRetainedMessages(input, budget);

		expect(result).toHaveLength(2);
		// Most recent 2 items, but in chronological order
		expect(result[0]).toEqual(userItem("second"));
		expect(result[1]).toEqual(userItem("third"));
	});

	test("excludes items over the per-item cap (default 32768 tokens, configurable)", () => {
		// 50K chars ≈ 12.5K tokens: kept under the default cap, dropped under a 10K cap (codex-rs's value).
		const envelope = userItem("x".repeat(50_000));
		expect(buildRetainedMessages([envelope, userItem("small")], 100_000)).toHaveLength(2);
		expect(buildRetainedMessages([envelope, userItem("small")], 100_000, 10_000)).toEqual([userItem("small")]);

		// 140K chars ≈ 35K tokens: over the default cap.
		const result = buildRetainedMessages([userItem("x".repeat(140_000)), userItem("small")], 100_000);
		expect(result).toEqual([userItem("small")]);
	});

	test("returns empty array for empty input", () => {
		expect(buildRetainedMessages([])).toEqual([]);
	});

	test("returns empty array when no items have retained roles", () => {
		const input = [
			assistantItem("reply"),
			functionCallItem("search"),
			functionCallOutputItem("results"),
		];
		expect(buildRetainedMessages(input)).toEqual([]);
	});

	test("returns empty array when budget is 0", () => {
		const input = [userItem("hello")];
		expect(buildRetainedMessages(input, 0)).toEqual([]);
	});

	test("uses the default budget constant when none specified", () => {
		// The default should be RETAINED_MESSAGE_TOKEN_BUDGET (65536).
		// With small items, all should fit.
		const input = [userItem("a"), userItem("b")];
		const result = buildRetainedMessages(input);
		expect(result).toHaveLength(2);
		// Verify the constant is exported as expected
		expect(RETAINED_MESSAGE_TOKEN_BUDGET).toBe(65_536);
	});

	test("deep-clones items so mutations don't affect the originals", () => {
		const original = userItem("original");
		const input = [original];
		const result = buildRetainedMessages(input, 100_000);

		// Mutate the result
		(result[0] as Record<string, unknown>).role = "mutated";
		expect(original.role).toBe("user");
	});

	test("budget boundary: item exactly at budget fits", () => {
		const item = userItem("test");
		const tokens = estimateItemTokens(item);
		const result = buildRetainedMessages([item], tokens);
		expect(result).toHaveLength(1);
	});

	test("budget boundary: item one token over budget does not fit", () => {
		const item = userItem("test");
		const tokens = estimateItemTokens(item);
		const result = buildRetainedMessages([item], tokens - 1);
		expect(result).toHaveLength(0);
	});
});

describe("selectRetainedMessages", () => {
	const user = (text: string) => ({ role: "user", content: [{ type: "input_text", text }] });
	const summaryItem = (text: string) => user(`${PI_COMPACTION_SUMMARY_PREFIX}${text}\n</summary>`);

	test("a generated summary is known by its position, never by its text: a pasted summary frame stays the newest user message", () => {
		const pasted = summaryItem("copied by a person\n\nNow do TASK-7.");
		const selection = selectRetainedMessages([user("older"), pasted], { summaryTokens: 10, dropSummaries: true });
		expect(selection).toEqual({ ok: true, items: [user("older"), pasted], sources: [0, 1] });
	});

	test("a recorded summary is never the newest user message; beside a new summary it is dropped, otherwise it is kept next", () => {
		const input = [summaryItem("earlier"), user("x".repeat(100_000)), user("x".repeat(100_000)), user("newest")];
		const beside = selectRetainedMessages(input, { budget: 40_000, summaryTokens: 10, summaries: new Set([0]), dropSummaries: true });
		expect(beside.ok && beside.sources).toEqual([2, 3]);
		// Native-only: the earlier summary is kept after the newest message, ahead of newer, larger messages.
		const nativeOnly = selectRetainedMessages(input, { budget: 40_000, summaries: new Set([0]) });
		expect(nativeOnly.ok && nativeOnly.sources).toEqual([0, 2, 3]);
		// The newest user message is the person's last one, even if the summary sits after it.
		const after = selectRetainedMessages([user("newest"), summaryItem("earlier")], { budget: estimateItemTokens(user("newest")), summaries: new Set([1]) });
		expect(after.ok && after.items).toEqual([user("newest")]);
	});

	test("an oversized newest message is kept whole within the budget, never cut; over the budget the selection refuses", () => {
		const image = (n: number) => ({ type: "input_image", image_url: `data:image/png;base64,${String(n).repeat(3_000)}` });
		const mixed = (images: number) => ({ role: "user", content: [{ type: "input_text", text: "START " + "t".repeat(130_000) + " END" }, ...Array.from({ length: images }, (_, n) => image(n % 10))] });
		// ~32,500 tokens of text plus 20 images: over the per-item cap, within the budget.
		const whole = selectRetainedMessages([user("older"), mixed(20)]);
		expect(estimateItemTokens(mixed(20))).toBeGreaterThan(MAX_SINGLE_ITEM_TOKENS);
		expect(whole.ok && whole.items.at(-1)).toEqual(mixed(20));
		// Over the whole budget: refused explicitly, never a selection without it or with part of it.
		expect(selectRetainedMessages([user("older"), mixed(90)])).toEqual({ ok: false, reason: "protected-message-too-large" });
		expect(selectRetainedMessages([user("x".repeat(300_000))])).toEqual({ ok: false, reason: "protected-message-too-large" });
	});

	test("an image-only newest message above the item cap but within the budget is kept whole", () => {
		const image = (n: number) => ({ type: "input_image", image_url: `data:image/png;base64,${String(n).repeat(6_000)}` });
		// 30 images at the request estimate's 4,800 characters each: ~36,000 tokens, over the 32,768 cap, under 65,536.
		const images = { role: "user", content: Array.from({ length: 30 }, (_, n) => image(n % 10)) };
		expect(estimateItemTokens(images)).toBeGreaterThan(MAX_SINGLE_ITEM_TOKENS);
		const selection = selectRetainedMessages([user("older"), images]);
		expect(selection.ok && selection.items.at(-1)).toEqual(images);
		// Over the whole budget, it is still refused explicitly.
		const many = { role: "user", content: Array.from({ length: 60 }, (_, n) => image(n % 10)) };
		expect(selectRetainedMessages([user("older"), many])).toEqual({ ok: false, reason: "protected-message-too-large" });
	});

	test("with known sources, the protected message is the person's newest, not a newer user item from another source", () => {
		const person = user("PERSON " + "p".repeat(124_000));
		const custom = user("CUSTOM " + "c".repeat(124_000));
		const reserve = 5_000;
		// By role alone, the custom item would be protected and the instruction dropped.
		const byRole = selectRetainedMessages([user("older"), person, custom], { summaryTokens: reserve });
		expect(byRole.ok && byRole.sources).toEqual([2]);
		const bySource = selectRetainedMessages([user("older"), person, custom], { summaryTokens: reserve, people: new Set([0, 1]) });
		expect(bySource.ok && bySource.sources).toEqual([1]);
		// No room for the person's message beside the summary: the selection fails rather than dropping it.
		expect(selectRetainedMessages([person, custom], { summaryTokens: 40_000, people: new Set([0]) }))
			.toEqual({ ok: false, reason: "over-budget" });
	});

	test("the selection reports an earlier summary it could not keep", () => {
		expect(selectRetainedMessages([user("older"), user("small")])).toEqual({ ok: true, items: [user("older"), user("small")], sources: [0, 1] });
		// ~40,000-token earlier summary beside a ~30,000-token newest message: it does not fit, and the selection says so.
		const input = [summaryItem("s".repeat(160_000)), user("PERSON " + "p".repeat(120_000))];
		const dropped = selectRetainedMessages(input, { summaries: new Set([0]) });
		expect(dropped.ok && dropped.sources).toEqual([1]);
		expect(dropped.ok && dropped.summaryDropped).toBe(true);
		// Beside a new summary that replaces it, nothing is reported dropped.
		const replaced = selectRetainedMessages(input, { summaries: new Set([0]), dropSummaries: true, summaryTokens: 100 });
		expect(replaced.ok && replaced.summaryDropped).toBeUndefined();
	});

	test("the newest Fabric instruction is protected beside the person's newest message; both whole, or the selection fails", () => {
		const person = user("PERSON " + "p".repeat(100_000));
		const fabric = user("FABRIC " + "f".repeat(100_000));
		const other = user("OTHER " + "o".repeat(80_000));
		// Positions: 0 older person, 1 person, 2 fabric, 3 other custom item (newest).
		const input = [user("older"), person, fabric, other];
		const both = selectRetainedMessages(input, { people: new Set([0, 1]), instructions: new Set([2]) });
		expect(both.ok && both.sources).toEqual([1, 2]);
		// Without the instruction set, the other item, not the Fabric one, competes for what is left.
		const personOnly = selectRetainedMessages(input, { people: new Set([0, 1]) });
		expect(personOnly.ok && personOnly.sources).toEqual([1, 3]);
		// Both cannot fit beside a summary: the summary is refused, not either of them.
		expect(selectRetainedMessages(input, { people: new Set([0, 1]), instructions: new Set([2]), summaryTokens: 20_000 }))
			.toEqual({ ok: false, reason: "over-budget" });
		// Both cannot fit at all: refused.
		const huge = user("FABRIC " + "f".repeat(170_000));
		expect(selectRetainedMessages([person, huge], { people: new Set([0]), instructions: new Set([1]) }))
			.toEqual({ ok: false, reason: "protected-message-too-large" });
	});

	test("an inline image counts as its encoded size, at most one request-estimate image", () => {
		const small = { role: "user", content: [{ type: "input_image", image_url: "data:image/png;base64,AAAA" }] };
		expect(estimateItemTokens(small)).toBe(Math.ceil(JSON.stringify(small).length / 4));
		const large = { role: "user", content: [{ type: "input_image", image_url: `data:image/png;base64,${"A".repeat(500_000)}` }] };
		expect(estimateItemTokens(large)).toBeLessThan(1_300);
	});
});
