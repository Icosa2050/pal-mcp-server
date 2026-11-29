# Opt-in OpenRouter request policy

Set `OPENROUTER_POLICY_CONFIG_PATH` to a JSON file before starting PAL:

```sh
export OPENROUTER_POLICY_CONFIG_PATH=/absolute/path/openrouter_policy.json
```

Start with [the example policy](examples/openrouter_policy.example.json).
The file is loaded when the OpenRouter provider is constructed; restart PAL after
editing it. Unset the variable (or set it to an empty string) to retain standard
OpenRouter behavior, including the existing request parameters and retry settings.
This feature does not change client or host configuration automatically.

The required top-level fields are:

- `timeout_seconds`: positive number, at most 900.
- `max_attempts`: integer, 1 or 2, including the initial attempt.
- `max_output_tokens`: positive integer output cap.
- `default_thinking_mode`: one of `minimal`, `low`, `medium`, `high`, `xhigh`, `max`.
- `models`: object keyed by canonical OpenRouter model identifiers. Each entry
  requires `supported_efforts`, a list drawn from the same ordered effort names,
  and may set `omit_temperature` to a boolean (default false).

Invalid configuration fails at startup. An invalid explicit thinking mode or output
limit fails before sending a governed request. Model entries in the example are
copied from a local policy snapshot, not a live catalog or a guarantee of current
endpoint support; maintain them as models change.

For models present in the policy:

- PAL `thinking_mode` becomes OpenRouter `reasoning.effort` in `extra_body`.
  Select the nearest supported effort at or above the requested mode, capped at
  the model's maximum. The list order does not matter. With no explicit mode,
  use `default_thinking_mode`. An empty list sends `reasoning.enabled=true`
  without claiming any particular effort. Governed models advertise thinking
  support to PAL tools so chat and other simple tools forward the caller's mode.
- `max_tokens` is the minimum of the caller's requested output limit (when
  provided), the policy cap, and the model catalog output limit (when known).
  Reasoning and visible output share this budget.
- `omit_temperature=true` removes temperature while retaining reasoning and
  output limits. This accommodates Gemini routes through Vertex.
- Every request sends `provider.zdr=true`, `provider.data_collection="deny"`, and
  `provider.require_parameters=true`. These values are applied last and cannot
  be weakened by request kwargs or routing configuration. No `model_providers`
  or `preset_providers` snapshot is used; OpenRouter chooses the route.
- Length-truncated, empty/whitespace-only, and missing answers raise a clear
  error and are never retried. Their billed usage and cost are still recorded
  in the usage ledger with `status="error"`. Normal policy calls record `ok`;
  billed API errors retain the existing error recording.
- The existing synchronous SDK client and PAL retry loop remain in use. SDK
  retries are disabled for these requests, leaving at most `max_attempts` PAL
  attempts. Existing PAL retry classification applies (including no retry for
  rate limits). A shared monotonic deadline includes retry waits: before each
  attempt the remaining budget is passed to the client's `httpx.Timeout`, and
  no further HTTP call starts after that budget expires. As with normal sync
  httpx timeouts, the limit applies to network phases/inactivity, not hard
  wall-clock cancellation of a trickling response. Local timeout does not
  guarantee an upstream provider stops work or billing.

Canonical names are resolved by PAL first. `:variant` and `@preset/...` suffixes
use the base model's policy while preserving the requested identifier on the wire.
Request-level privacy settings may supersede preset provider preferences. Governed
models requiring the OpenAI Responses endpoint are rejected before transmission;
this policy supports chat completions only.

Models absent from the policy pass through with **standard behavior**, including
standard retry/timeout settings and response handling. PAL logs a warning once per
missing base model per provider instance. Policy privacy, effort, output and answer
checks do not apply to those models; existing PAL allowlists and restrictions still
apply. The policy does not create a model allowlist.
