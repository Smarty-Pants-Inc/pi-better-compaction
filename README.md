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
| `retainedMessageMaxItemTokens` | `number` | `32768` | Streaming compaction protocol only: an older user/developer/system message estimated (JSON length / 4) above this many tokens is not kept beside the compaction blob. The newest message the user wrote (by provenance, or on a re-compaction with none written since, the one the previous checkpoint kept) is exempt: it stays whole while it fits the 65,536-token retained budget and is cut, keeping its start and end on character boundaries, only beyond that budget. When that message is in the live tail after the compaction blob, it is sent there unchanged and no older message is exempt. codex-rs uses 10000; the higher default keeps a host's long first prompt (for example a ~45 KB task envelope). |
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
   - Beside it, V2 also writes Pi's own text summary of the compacted range: Pi's `compact()`, on `compactionModel` if set, else the current model, at the resolved endpoint. It runs in parallel with the native request. When the extension owns the attempt (the managed OpenAI route, or a launcher's claim), no local fallback is authorized: the summary is requested only once the native blob has arrived, so a refused attempt sends nothing more, and it is written by the current model on the native route, never by `compactionModel`. The provider's blob need not carry every fact, and the newest retained messages can crowd out older ones. The summary opens the window, as Pi places its own summary: `[summary, ...retained, blob, ...tail]`. It covers what Pi would summarize and what it would keep, because the blob replaces both; an inline (pre-request) checkpoint summarizes everything Pi still shows. The newest message the person wrote is reserved first; the summary takes the rest of the 65,536-token retained budget and other retained messages get what is left. A summary that would cut or drop that message is declined (`over-budget`). An earlier summary it replaces is not retained again. The entry's summary is the same text, so Pi's next compaction updates it, and a model that cannot replay the blob still reads it. The details record `textSummary: true`, `textSummaryChars` and `textSummaryIndex`. If the summary fails or does not fit, the provider's checkpoint is still committed, native-only, with `textSummary: false`, a content-free `textSummaryReason`, the placeholder summary, and one warning per reason. The native request and blob are unchanged.
   - If the V2 input would exceed the route's input limit, compact the largest fitting complete prefix. Keep the last assistant tool-call group and all its results together after the server checkpoint. Older retained messages are optional: they are dropped, oldest first, before a turn that fits without them is refused; the newest message the person wrote is kept. A single result too large to replay is retained beside the session in a private, paged JSONL file; the matching result gives the absolute path and reading instructions. Keep these files with the session.
   - V2 counts the last applicable provider usage plus the unmeasured serialized suffix and framing (the whole request if no usage applies). It estimates that part at 8 and 3.5 characters per token. These are **estimates**, not tokenizer guarantees: sparse loopback fixtures modeled 415,074 input tokens for a fresh prompt and 486,199 with a measured prefix (~8 characters per new token); measured dense ASCII was closer to 4 bytes per token.
   - If even the lower estimate reaches the input budget, compact before dispatch. Where the estimates straddle the budget, allow one ordinary request rather than prematurely discarding sparse input. This deliberately risks a route refusal; recovery relies on a confirmed refusal before any output, tool effect or billed usage, never on a timeout or HTTP status alone. Only one smaller native prefix recovery is allowed. Measurement leaves the output allowance unchanged. On routes with a separate input limit, inline compaction and replay supply the reserved output allowance only if the incoming request has no ceiling. A limit already set by Pi or the caller is preserved. If there is no safe cut, use a larger model or branch with `/tree` and send smaller parts. Do not repeat completed tool calls.
   - **V1**: POSTs to `/responses/compact`; receives an opaque compacted window.
   - If the latest compaction is a readable Pi or Anthropic summary, native compaction starts from the summary and the messages Pi still shows the model. It does not resend the replaced history or the signed Anthropic block.
   - On success, the compacted window is stored and replayed on subsequent requests via `before_provider_request`.
   - Replay requires the original provider, API and model. If the latest compaction has only the placeholder summary (always V2, or V1 without extracted text), selecting an incompatible model shows a UI warning: only retained messages remain available, and `/tree` can branch from before the first incompatible compaction (branching just before the latest one may leave earlier opaque checkpoints). Warnings are deduplicated per checkpoint and model within the current session; readable summaries do not trigger them. Configured base URLs are not compared for this warning because OAuth can resolve a different endpoint.

2. **Anthropic Messages API** (`anthropic-messages`) → send Pi's own serialized request for the messages Pi would discard, with `compaction: {type: "summarize"}` and the `compact-2026-09-04` beta:
   - The response holds one signed `compaction` block. It is stored in the compaction entry's `details`, keyed by provider, API, model and base URL. Its text is also the entry summary.
   - Later requests for the same provider and model replace Pi's summary message with the block, verbatim, as the first message. Only a first message that starts with exactly Pi's framed summary is replaced; any further parts of it follow the block. Pi's kept messages stay unchanged.
   - **Managed routes.** A launcher that routes the provider through a per-launch loopback broker registers the extension as `register(pi, undefined, binding)` with `binding = {v: 1, provider, api: "anthropic-messages", model, broker, tag}`, and writes the same binding, for this launch, into `route-mask.json` beside Pi's agent files (`{"forms": [...], "binding": {...}}`). The `tag` (`pbc-route/v1/<64 hex>`, see `src/route-binding.ts`) identifies the upstream route without the broker port, token or session, and replaces the base URL in stored checkpoints, so a new launch on a new port keeps replaying the block. A launch is managed when the mask exists, cannot be checked, or a binding was passed. In a managed launch, blocks are read and written only when the registered binding equals the mask's binding field for field, exactly one registration serves the session, and the binding names the live provider, model and broker; otherwise (no, invalid, stale, unexpected or duplicate binding, a mask without a binding, or auth resolved to another endpoint) Pi's summary is used and no block is stored. Legacy URL checkpoints are not replayed there. Each replay decision of a managed launch is recorded as a content-free `pi-better-compaction.anthropic-replay-decision` session entry (reason code, eight-digit hashes, and whether a request with the beta was sent).
   - A summary request reuses the tool declarations of the same session's latest live request in the same process. Pi exposes its current declarations only through a live request, so if none was made yet (or it had none) and the summarized history holds tool calls, no summary request is sent: a managed launch cancels the compaction, an ordinary install falls back to the configured or Pi's own compaction. The same happens when the serialized summary request uses a tool that its declarations do not list with an input schema.
   - A checkpoint is stored under the model its summary request was serialized for.
   - A stored base URL never keeps its userinfo (`user:password@`), query or fragment: they are replaced by a hash of what was removed (`#pbc-cred-<16 hex>`), so URLs that differ only there stay distinct. Debug artifacts redact URL userinfo and credential-like query parameters.
   - After a switch to another provider or model, Pi's summary is sent instead. A block is never sent to a different provider or model.
   - If the provider rejects a request that carries the block with an HTTP 400 that names the `compaction` block (for example, `invalid signature in compaction block` after an account failover), or with the 400 that refuses `compaction` next to a gateway-added `context_management`, the block is retired for the session. The failed reply is omitted from model context, and Pi resends the turn once with its own summary. A `pi-better-compaction.anthropic-replay-decision` entry records the decline (reason `rejected-by-provider`) in every launch, and a warning is shown (on stderr without a UI). A Pi that withholds provider error text records only `Anthropic API error (400)` for such a reply and fires no `after_provider_response` for it; on a request that carried the block, that bare 400 also retires the block, because the plain summary is always a valid request. Rate limits, 5xx errors and other classified 400s (for example `: context length exceeded`) do not retire the block.
   - Some gateways add `context_management` to every thinking request (CLIProxyAPI does with Claude subscriptions), which Anthropic refuses next to `compaction`. On that specific 400 the summary is requested once more without thinking. Thinking blocks already in the history are still sent, and later turns keep the session's thinking level.
   - The compaction threshold stays in Pi's `compaction` settings.

3. **Not a native API, or native compact failed** → if `compactionModel` is configured and differs from the current model, run pi's built-in `compact()` with that model.

4. **No fallback configured** → pi's default compaction runs as if the extension weren't installed.

After a **failed native compaction** (a refused or failed Anthropic or Responses request, an invalid result, a failed or throwing credential lookup for a supported route, or missing tool declarations; an API without native compaction is not a failure), the local summary is never passed off as a native checkpoint:
- a content-free `pi-better-compaction.compaction-fallback` session entry records `{v, reason, provider, api, model, status, via}`;
- a warning is shown in Pi's UI, or written to stderr when there is no UI (in Pi's RPC mode, whose client may drop notifications, it goes to both). It states a fixed reason and HTTP status (for example `native compaction refused (HTTP 400); used a local summary by …`) and never includes provider error text;
- the summary is written by the configured `compactionModel`, or else by the current model through pi's `compact()`, at the endpoint (base URL and headers) the credential resolves to, and its details carry `fallback: true` and `fallbackReason`. Only if that also fails is the compaction handed off to pi's own default compaction (`via: "pi-default"`, recorded before it); the warning reports the handoff, not a summary, since that attempt can fail too.
Managed launches that cancel instead of falling back are unchanged. In a managed (route-bound) Anthropic launch, a manual `/compact` whose native summary fails or is refused is cancelled before any local summary is requested, because the launcher accepts only a signed checkpoint there: the entry records `via: "cancelled"` and the warning says no local summary was written. Automatic compaction in a managed launch keeps the marked local summary.

Selection is by API type, not provider — any OpenAI-compatible proxy speaking a Responses API gets a native compact attempt. If the endpoint doesn't support it, the request fails and falls through to the configured fallback.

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
