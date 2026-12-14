import { describe, expect, test } from "bun:test";
import {
	buildRetainedMessages,
	estimateItemTokens,
	isRetainedItem,
	RETAINED_MESSAGE_TOKEN_BUDGET,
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

	test("keeps the newest user message whole while it fits the budget, even over the per-item cap", () => {
		// 164K chars ≈ 41K tokens: over the default 32,768-token cap, within the 65,536-token budget.
		const page = userItem("row;".repeat(41_000));
		const older = userItem("y".repeat(140_000));
		const result = buildRetainedMessages([userItem("seed"), older, page]);
		// The older oversized item keeps the per-item rule; the newest stays byte-identical.
		expect(result).toEqual([userItem("seed"), page]);
		expect(JSON.stringify(result.at(-1))).not.toContain("characters cut here");
	});

	test("cuts the newest user message to the budget only when it is larger than the budget", () => {
		const huge = userItem("A".repeat(150_000) + "z".repeat(150_000)); // ≈ 75K tokens, over the 65,536 budget
		const result = buildRetainedMessages([userItem("seed"), huge]);
		const kept = result.at(-1) as { role: string; content: Array<{ text: string }> };
		expect(kept.role).toBe("user");
		expect(estimateItemTokens(kept)).toBeLessThanOrEqual(RETAINED_MESSAGE_TOKEN_BUDGET);
		const text = kept.content[0]!.text;
		expect(text).toContain("characters cut here so this message fits beside the compaction");
		expect(text.startsWith("AAAA")).toBe(true);
		expect(text.endsWith("zzzz")).toBe(true);
	});

	test("keeps the newest message a person wrote whole by provenance, while a later converted user item keeps the per-item cap", () => {
		const page = userItem("row;".repeat(41_000)); // ≈ 41K tokens: over the per-item cap, within the budget.
		const converted = userItem("bash output ".repeat(12_000)); // ≈ 36K tokens, a user item Pi converted.
		const result = buildRetainedMessages([userItem("seed"), page, converted], undefined, undefined, 1);
		expect(result).toEqual([userItem("seed"), page]);
	});

	test("sizes an inline image at a fixed size, so the newest message with a large image stays whole", () => {
		const withImage = {
			role: "user",
			content: [
				{ type: "input_text", text: "row;".repeat(35_000) }, // ≈ 35K tokens: over the per-item cap.
				{ type: "input_image", image_url: `data:image/png;base64,${"A".repeat(1_000_000)}` },
			],
		};
		const result = buildRetainedMessages([userItem("seed"), withImage]);
		expect(result).toEqual([userItem("seed"), withImage]);
	});

	test("cuts an over-budget newest message on character boundaries, never leaving half a surrogate", () => {
		const huge = userItem("😀".repeat(150_000)); // 300K UTF-16 units ≈ 75K tokens, over the 65,536 budget.
		const kept = buildRetainedMessages([huge]).at(-1) as { content: Array<{ text: string }> };
		const text = kept.content[0]!.text;
		expect(text).toContain("characters cut here so this message fits beside the compaction");
		expect(estimateItemTokens(kept)).toBeLessThanOrEqual(RETAINED_MESSAGE_TOKEN_BUDGET);
		expect(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/.test(text)).toBe(false);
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
