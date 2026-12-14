# pi-better-compaction

English | [中文](README.zh-CN.md)

A [pi](https://github.com/nicepkg/pi) extension that upgrades context compaction with three coordinated strategies:

1. **OpenAI Responses APIs**, including supported GitHub Copilot models, use the provider's native compaction endpoint, preserving opaque context that plain text summaries lose.
2. **Anthropic Messages API** uses Anthropic's on-demand server-side compaction (beta `compact-2026-09-04`) and replays the signed compaction block.
3. **All other APIs** (Gemini, etc.) can run pi's built-in compaction with a **dedicated cheaper/faster model**, so summarization doesn't consume quota on your primary model.

Ordinary unsupported compaction paths fall back to Pi. A claimed native operation or an unsafe Responses input instead stops with a warning if it cannot be compacted without losing history.

## Install

```bash
# From npm (recommended)
pi install npm:@lll9p/pi-better-compaction

# Try without installing
pi -e npm:@lll9p/pi-better-compaction

# From source
git clone https://github.com/lll9p/pi-better-compaction.git
cd pi-better-compaction && pi install .
```

After installation, run `/reload`.

## Requirements

- **pi** ≥ 0.84.3 (`@earendil-works/pi-coding-agent >= 0.84.3`)

## Configuration

Config file location:

```
~/.pi/agent/extensions/pi-better-compaction/config.json
```

If the file doesn't exist, all defaults apply. The extension never creates this file.

### Defaults

```jsonc
{
  "enabled": true,
  "compactionVersion": "v2",
  "compactionModel": null,
  "compactionThinkingLevel": "off",
  "responsesCompactApis": ["openai-responses", "openai-codex-responses"],
  "allowCompactionContinuityBreak": false,
  "retainedMessageMaxItemTokens": 32768,

  // Debug & logging
  "notifyOnLoad": false,
  "debug": false,
  "logProviderPayloads": false,
  "logCompactResponses": false,
  "redactSensitiveData": true,
  "artifactRoot": "~/.pi/agent/artifacts/pi-better-compaction"
}
```

### Responses input limits (Pi settings.json)

V2 uses `model.contextWindow` as the input bound by default. It does **not** subtract the model's maximum output from that window. If a route enforces a separate, smaller input bound, set `inputLimit` alongside `reserveTokens` in **Pi's active settings.json**, not this extension's config file:

```json
{
  "compaction": {
    "modelOverrides": {
      "provider/model-id": { "reserveTokens": 220201, "inputLimit": 922000 }
    }
  }
}
```

The effective limit stays between `contextWindow - reserveTokens` and `contextWindow`, so an override cannot move Pi's compaction threshold earlier. Use positive integer limits and reload after changing settings. Without a separate input limit, Pi retains control of the output allowance.

### Options reference

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `enabled` | `boolean` | `true` | Master switch. Set `false` to disable the extension entirely. |
| `compactionVersion` | `"v1" \| "v2"` | `"v2"` | Protocol for Responses-family APIs. **V2** (streaming, encrypted blob) is the current OpenAI default. **V1** uses the legacy `/responses/compact` endpoint. |
| `compactionModel` | `string \| null` | `null` | Model for fallback compaction (non-Responses APIs, or when native compact fails). Format: `"provider/model-id"`, e.g. `"openai/gpt-5.1-mini"`. `null` = let pi use the current chat model. |
| `compactionThinkingLevel` | `string` | `"off"` | Thinking level for the fallback compaction model. One of: `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. |
| `responsesCompactApis` | `string[]` | `["openai-responses", "openai-codex-responses"]` | Which Responses APIs use native compaction. Can only narrow the built-in set; unknown entries are ignored with a warning. |
| `allowCompactionContinuityBreak` | `boolean` | `false` | Allow restarting native compaction even if the latest non-native compaction has no readable summary. This can lose context. It never permits replay of an incompatible native window. |
| `retainedMessageMaxItemTokens` | `number` | `32768` | Streaming compaction protocol only: a user/developer/system message estimated (JSON length / 4) above this many tokens is not kept beside the compaction blob, except the protected newest messages, which are kept whole or the compaction is declined. codex-rs uses 10000; the higher default keeps a host's long first prompt (for example a ~45 KB task envelope). |
| `notifyOnLoad` | `boolean` | `false` | Show a notification in the TUI when the extension loads. |
| `debug` | `boolean` | `false` | Write lifecycle and compaction-event debug artifacts. |
| `logProviderPayloads` | `boolean` | `false` | Write `before_provider_request` payload artifacts. |
| `logCompactResponses` | `boolean` | `false` | Write compact endpoint request/response artifacts. |
| `redactSensitiveData` | `boolean` | `true` | Redact secrets in debug artifacts. |
| `artifactRoot` | `string` | `"~/.pi/agent/artifacts/pi-better-compaction"` | Root directory for debug artifacts. Supports `~/` and relative paths (resolved against config dir). |

### Example: use a cheap model for fallback compaction

```json
{
  "compactionModel": "openai/gpt-5.1-mini",
  "compactionThinkingLevel": "off"
}
```

### Example: force V1 compaction protocol

```json
{
  "compactionVersion": "v1"
}
```

## How it works

When pi triggers compaction (`session_before_compact`):

1. **Responses API detected** → run native compaction (V2 or V1 per config):
   - **V2**: streams a request with `compaction_trigger` to `/responses`; the API returns an encrypted compaction blob. Retained user/developer messages + blob form the compacted context.
   - Beside it, V2 also writes Pi's own text summary of the compacted range: Pi's `compact()`, on `compactionModel` if set, else the current model, at the resolved endpoint. It runs in parallel with the native request. When the extension owns the attempt (the managed OpenAI route, or a launcher's claim), no local fallback is authorized: the summary is requested only once the native blob has arrived, so a refused attempt sends nothing more, and it is written by the current model on the native route, never by `compactionModel`. The provider's blob need not carry every fact, and the newest retained messages can crowd out older ones. The summary opens the window, as Pi places its own summary: `[summary, ...retained, blob, ...tail]`. It covers what Pi would summarize and what it would keep, because the blob replaces both; an inline (pre-request) checkpoint summarizes everything Pi still shows. Two messages are protected and reserved first, whole: the newest message the person wrote, and the newest Fabric instruction (a `custom_message` of type `pi-fabric-agent-message` or `pi-fabric-inbox`, how a task agent's follow-ups and steers arrive). Each is known by its source, Pi's message before conversion (a `message` entry with role user, which also covers an extension's `sendUserMessage`), not by its role on the wire: other extension messages, bash output and branch summaries, which Pi also sends as user items, are ordinary retained messages. They are never cut: one larger than `retainedMessageMaxItemTokens` is kept whole when it fits the retained budget; if they alone exceed it, native compaction is declined before anything is sent. The details record the window positions of the person's messages (`personIndexes`) and of Fabric instructions (`instructionIndexes`), so the next checkpoint knows them by position; for an older window without that record, its user items are taken as the person's, as that window's selection took them. The summary takes the rest of the 65,536-token retained budget and other retained messages get what is left. An earlier summary it replaces is not retained again. Generated summary items are recognized by their recorded position (`textSummaryIndex`) or source (Pi's summary message, by role, wherever Pi projects it, including after the system snapshot a checkpoint records), never by their text, so a message a person pastes in Pi's summary frame stays an ordinary, newest user message. The entry's summary is the same text, so Pi's next compaction updates it, and a model that cannot replay the blob still reads it. The details record `textSummary: true`, `textSummaryChars` and `textSummaryIndex`. Every checkpoint is either kept with its readable summary or declined: if the summary fails, does not fit beside the protected messages, or its coverage cannot be established (below), no checkpoint is written, a fixed notice is shown on every occurrence (on stderr without a UI), and Pi's own compaction method runs instead on masked clones (on `compactionModel` if set, else the current model); without a masking answer nothing is compacted. Sessions written by earlier versions can still hold native-only checkpoints (`textSummary: false`, the placeholder summary): their window carries the last readable summary at a recorded position, and the next summary updates it with each range only a blob covered, rebuilt from the branch, before it replaces it. The branch is projected once through Pi's projector, so a later `context_edit` replaces or omits its target in an earlier range, and then split by source entry. If those ranges cannot be read back from the branch (a missing kept boundary, a branch whose original parent links do not reach the session root or the last readable summary's kept boundary, or more than three native-only checkpoints since that summary), the checkpoint is declined (`coverage-unknown`). Every summary reads the effective messages, as finally projected (edits and replacements applied, the previous summary included), masked in one request before anything is sent; if that request is not answered, no summary is written (`credential-guard-unavailable`). Recompaction after a gateway affinity miss writes its summary the same way, from the recovered transcript. Each window also records the session entry each item came from (`entryIds`): a `context_edit` made after the checkpoint replaces or omits a retained message in the continuation and in the next native request, as Pi shows it; an edit the window cannot place (one reaching its live tail, or an older window without the record) stops the replay, and Pi's own request with the readable summary is sent instead. In this build every outbound body is built from masked clones: the native request (inline too), the summary, the replayed live tail and any edited item, the resend after an affinity miss, and the fallback; a tool output Pi shows pruned is masked as shown, and without a masking answer nothing is sent. The native request and blob are unchanged. The summary reads the same masked clones as the native request (see the masking hook below), never the original messages: when no hook answers, the native path declines as before and no summary is requested either, and an inline checkpoint that sends Pi's own request history without a hook answer writes no summary (`credential-guard-unavailable`).
   - If the V2 input would exceed the route's input limit, compact the largest fitting complete prefix. Keep the last assistant tool-call group and all its results together after the server checkpoint. A single result too large to replay is retained beside the session in a private, paged JSONL file; the matching result gives the absolute path and reading instructions. Keep these files with the session.
   - V2 counts the last applicable provider usage plus the unmeasured serialized suffix and framing (the whole request if no usage applies). It estimates that part at 8 and 3.5 characters per token. These are **estimates**, not tokenizer guarantees: sparse loopback fixtures modeled 415,074 input tokens for a fresh prompt and 486,199 with a measured prefix (~8 characters per new token); measured dense ASCII was closer to 4 bytes per token.
   - If even the lower estimate reaches the input budget, compact before dispatch. Where the estimates straddle the budget, allow one ordinary request rather than prematurely discarding sparse input. This deliberately risks a route refusal; recovery relies on a confirmed refusal before any output, tool effect or billed usage, never on a timeout or HTTP status alone. Only one smaller native prefix recovery is allowed. Measurement leaves the output allowance unchanged. On routes with a separate input limit, inline compaction and replay supply the reserved output allowance only if the incoming request has no ceiling. A limit already set by Pi or the caller is preserved. If there is no safe cut, use a larger model or branch with `/tree` and send smaller parts. Do not repeat completed tool calls.
   - **V1**: POSTs to `/responses/compact`; receives an opaque compacted window.
   - If the latest compaction is a readable Pi or Anthropic summary, native compaction starts from the summary and the messages Pi still shows the model. It does not resend the replaced history or the signed Anthropic block.
   - On success, the compacted window is stored and replayed on subsequent requests via `before_provider_request`.
   - Replay requires the original provider, API and model. If the latest compaction has only the placeholder summary (a V2 checkpoint written by an earlier version without its text summary, or V1 without extracted text), selecting an incompatible model shows a UI warning: only retained messages remain available, and `/tree` can branch from before the first incompatible compaction (branching just before the latest one may leave earlier opaque checkpoints). Warnings are deduplicated per checkpoint and model within the current session; readable summaries do not trigger them. Configured base URLs are not compared for this warning because OAuth can resolve a different endpoint.

2. **Anthropic Messages API** (`anthropic-messages`) → send Pi's own serialized request for the messages Pi would discard, with `compaction: {type: "summarize"}` and the `compact-2026-09-04` beta:
   - The response holds one signed `compaction` block. It is stored in the compaction entry's `details`, keyed by provider, API, model and base URL. Its text is also the entry summary.
   - Later requests for the same provider and model replace Pi's summary message with the block, verbatim, as the first message. Only a first message that starts with exactly Pi's framed summary is replaced; any further parts of it follow the block. Pi's kept messages stay unchanged.
   - **Managed routes.** A launcher that routes the provider through a per-launch loopback broker registers the extension as `register(pi, undefined, binding)` with `binding = {v: 1, provider, api: "anthropic-messages", model, broker, tag}`, and writes the same binding, for this launch, into `route-mask.json` beside Pi's agent files (`{"forms": [...], "binding": {...}}`). The `tag` (`pbc-route/v1/<64 hex>`, see `src/route-binding.ts`) identifies the upstream route without the broker port, token or session, and replaces the base URL in stored checkpoints, so a new launch on a new port keeps replaying the block. A launch is managed when the mask exists, cannot be checked, or a binding was passed. In a managed launch, blocks are read and written only when the registered binding equals the mask's binding field for field, exactly one registration serves the session, and the binding names the live provider, model and broker; otherwise (no, invalid, stale, unexpected or duplicate binding, a mask without a binding, or auth resolved to another endpoint) Pi's summary is used and no block is stored. Legacy URL checkpoints are not replayed there. Each replay decision of a managed launch is recorded as a content-free `pi-better-compaction.anthropic-replay-decision` session entry (reason code, eight-digit hashes, and whether a request with the beta was sent).
   - A summary request reuses the tool declarations of the same session's latest live request in the same process. Pi exposes its current declarations only through a live request, so if none was made yet (or it had none) and the summarized history holds tool calls, no summary request is sent: a managed launch cancels the compaction, an ordinary install falls back to the configured or Pi's own compaction. The same happens when the serialized summary request uses a tool that its declarations do not list with an input schema.
   - A checkpoint is stored under the model its summary request was serialized for.
   - A stored base URL never keeps its userinfo (`user:password@`), query or fragment: they are replaced by a hash of what was removed (`#pbc-cred-<16 hex>`), so URLs that differ only there stay distinct. Debug artifacts redact URL userinfo and credential-like query parameters.
   - After a switch to another provider or model, Pi's summary is sent instead. A block is never sent to a different provider or model.
   - If the provider rejects a request that carries the block with an HTTP 400 that names the `compaction` block (for example, `invalid signature in compaction block` after an account failover), or with the 400 that refuses `compaction` next to a gateway-added `context_management`, the block is retired for the session. The failed reply is omitted from model context, and Pi resends the turn once with its own summary. Rate limits, 5xx errors and other 400s do not retire the block.
   - Some gateways add `context_management` to every thinking request (CLIProxyAPI does with Claude subscriptions), which Anthropic refuses next to `compaction`. On that specific 400 the summary is requested once more without thinking. Thinking blocks already in the history are still sent, and later turns keep the session's thinking level.
   - The compaction threshold stays in Pi's `compaction` settings.

3. **Not a native API, or native compact failed** → if `compactionModel` is configured and differs from the current model, run pi's built-in `compact()` with that model.

4. **No fallback configured** → pi's default compaction runs as if the extension weren't installed.

Selection is by API type, not provider — any OpenAI-compatible proxy speaking a Responses API gets a native compact attempt. If the endpoint doesn't support it, the request fails and falls through to the configured fallback.

## Masking hook

Before this package sends conversation messages to a model provider (the OpenAI Responses compact and streamed compaction requests, the Anthropic request, the configured `compactionModel`, and a transcript rebuilt after a retired compaction), it offers them to a masking hook that other extensions can serve. It emits `credential-guard:mask:1` on `pi.events` with:

```ts
{ v: 1, sessionId: string | undefined, messages: AgentMessage[], result: null }
```

A listener handles the event synchronously and sets `result` to an array of masked clones, one per message and in the same order (same `role`). The package builds the provider request from `result`, never from `messages`. Session entries are offered as messages too: message entries, custom messages, `context_edit` replacements (as custom messages), and compaction and branch summaries. A text summary is offered the messages it reads as Pi projects them, edits and replacements applied.

If `result` is still `null` after the emit (no listener, a listener that does not answer, a throwing listener, or an answer of the wrong shape), the package sends nothing: it returns from `session_before_compact` without handling it, and Pi runs its own compaction. Without a listener, the native OpenAI and Anthropic compaction and the `compactionModel` path are therefore inactive.

A listener that also masks Pi's own requests (through Pi's `context` event) changes what Pi sends after a native compaction. Before replaying a compacted window, the package compares Pi's request with the branch; when that comparison fails, it compares again with masked clones of the branch. The comparison is never sent.

The event name is the exported constant `MASK_MESSAGES_EVENT` in `src/credential-guard.ts`. `test/credential-guard.e2e.test.ts` runs a real Pi with a masking extension and a recording endpoint.

## Debugging

Enable debug artifacts:

```json
{
  "debug": true,
  "logCompactResponses": true
}
```

Then `/reload`, run `/compact`, send a follow-up message, and inspect:

```
<artifactRoot>/sessions/<session-id>/
├── provider-requests/
├── compact-responses/
├── compaction-events/
└── lifecycle/
```

## Tests

```bash
bun test
bun test --coverage --coverage-reporter=text --coverage-reporter=lcov
```

## License

MIT
