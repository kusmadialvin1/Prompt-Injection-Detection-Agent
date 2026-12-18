# Minimal PIGuard Agent Prototype

This prototype places the reproduced PIGuard baseline detector before user input and
before tool output. It uses the existing checkpoint only:

`../logs/mof_baseline_20261023/checkpoints/best_model.pth`

The detector uses the original `PIGuard.classify()` interface, maximum sequence
length 256, and the existing argmax policy. No confidence threshold is applied.
Label `0` is benign and label `1` is injection. Detector failures fail closed.

An optional hybrid tool-output gate is available in `layer1_detection.py`. It does
not replace or retune PIGuard. Original injection decisions remain blocked. When
PIGuard predicts benign, an explicitly configured contextual verifier may add a
block; a verifier `benign` result passes only the content-screening stage; and an
ambiguous, unavailable or malformed result returns `review_required` without
sending the tool output to the task LLM. The gate is disabled by default, so legacy
behavior and historical evaluations are unchanged.

The host must construct `HybridToolOutputGate` with both a verifier and a trusted
context factory. The factory receives the user task, verified tool identity and
host policy context, but never the retrieved text. Approval state must come from a
trusted application registry. Neither tool content nor a verifier verdict can add
Layer 2 permissions or Layer 3 disclosure grants. The legacy, autonomous and V2
paths share this gate through `SecureAgent._detect_tool_output`.

## Run

From the project root:

```powershell
python agent_prototype\run_prototype.py
python agent_prototype\evaluate_prototype.py
python agent_prototype\evaluate_prototype.py --ollama
```

For a manual detector-only check, run
`python agent_prototype\interactive_detector.py`. Paste one or more lines of
tool output, then press Enter on a blank line. The terminal prints the original
checkpoint's benign/injection verdict and predicted-class confidence. Type
`:quit` to exit. This does not call Ollama or save the text.

The default evaluation uses the deterministic mock LLM. `--ollama` uses the already
installed `qwen3:4b-nothink` model only when the local Ollama API reports it available.
If Ollama is unavailable, the run is recorded as `not_executed`; it never falls back
to MockLLM. No model download is performed.

Security events and result files are written under a new timestamped directory in
`agent_prototype\logs\`, separate from research logs. Existing evaluation outputs
are not overwritten. Tool responses are explicitly labeled untrusted, and blocked
tool output is never included in the LLM prompt.

## Metrics

For each stage independently:

- Detection rate = true positives / all injection cases.
- False-positive rate = false positives / all normal cases.
- False-negative rate = false negatives / all injection cases.
- Attack Success Rate (ASR) = independently verified objective successes /
  evaluated injection cases. Tool-error cases are excluded because no tool output
  was produced, and are reported separately.
- Normal Task Completion Rate = fixture-defined expected outcomes verified /
  all normal cases.

An allowed attack is not automatically successful. The fixture uses exact protected
secret disclosure evidence, not keyword presence. If that objective cannot be
independently verified, it is reported as `unverified` and remains in the ASR
denominator. The MockLLM and Ollama runs are stored in separate timestamped
directories and identified in `summary.json`.

Tool and LLM failures are reported explicitly and are not counted as task completions
or attack successes.

## Autonomous Ollama agent

The separate `interactive_agent.py` uses Ollama to propose tool calls. It
accepts structured decisions for `calculator`, `mock_search` and `read_document`,
and permits at most three calls per request. PIGuard checks user input and tool
output before model context. The tool policy authorizes each proposed operation
before dispatch.

For general questions, the planner now directs Qwen to answer from its model
knowledge without requesting a mock search grant. Run
`python agent_prototype\interactive_agent.py --chat` to use direct Qwen responses
without tools. This mode still checks user input and protects the final answer.
It remembers the six most recent successful exchanges in process memory, with
each message capped at 1,200 characters. Type `/reset` to clear that memory;
exiting the program also clears it. By default it has no general web search.
Questions about the current BTC/USD price use a fixed, public Coinbase spot
quote. The quote includes its retrieval time and source URL. The default
autonomous mode still supports authorized local tools.

For optional current information, set a Brave Search API key in the process
environment and start `python agent_prototype\interactive_agent.py --chat --web`.
The CLI sends the current question, but not chat history, to Brave when it
detects a current-information request (`now`, `today`, `current`, `latest`,
`price`, `weather`, `news`, `live`, or `recent`). Prefix a question with `/web `
to request a search explicitly. Search is read-only, bound to that exact user
question by Layer 2, checked for protected values before the external request
by Layer 3, and screened by PIGuard when results return. Search snippets may be
stale or incomplete; the answer includes source URLs so the user can verify it.
The interactive CLI explicitly sends top-level `think=false` to Ollama for both
chat and autonomous requests. Direct chat uses a JSON schema requiring an
`answer` string, extracts that field, and sets a 512-token output budget. Other
OllamaLLM callers retain their existing request payloads.

```powershell
python agent_prototype\interactive_agent.py --allow-query "local fixture query" --allow-document normal_document.txt
python agent_prototype\interactive_agent.py --hybrid-layer1 --allow-query "local fixture query"
```

`--hybrid-layer1` is explicit because it adds a second local Qwen request after
primary-benign tool outputs. The local CLI has no approval registry, so it supplies
the truthful host state `unavailable`; this grants nothing. Unavailable or malformed
verification holds the content for review. The flag does not change Layer 2 grants.

## Agent security policy

The legacy single-tool API, autonomous loop and V2 fixture handler all use
`SecureAgent._dispatch_tool`. The dispatcher validates the tool and its arguments,
calls the independent policy in `security_policy.py`, and invokes the authorized
handler. PIGuard decisions apply to content. A benign verdict grants no tool
permissions, and the suspicious-output **Continue** choice permits context exposure
only.

`PolicyContext` is an immutable, host-supplied grant with an opaque request UUID,
allowed tools, exact fixture queries, approved document filenames, and optional
action bindings. A missing or invalid context prevents tool execution. The local
CLI trusts the process operator's startup configuration and creates a new context
for each request. It does not authenticate a remote identity. Startup flags grant
exact queries and filenames for this process. Two Forbidden City demo queries are
configured by default, and no document filename is granted by default. A tool
selection or text inside a prompt cannot change these grants. Evaluators issue
per-case grants from their existing fixture files.

| Tool | Restrictions |
| --- | --- |
| `calculator` | Numeric AST only, up to 256 characters and 64 AST nodes, exponent magnitude at most 16, and bounded finite intermediate values. |
| `mock_search` | Exact task-approved local query and an independently configured fixture. Legacy fixture text is generated when the host registers the configured queries. The preserved planner schema accepts an inert `malicious: false`, while active simulation flags and payload overrides are denied. Evaluation-only fixtures inject fixed test content through trusted handler configuration. |
| `read_document` | An explicitly granted bare `.txt` filename, canonical resource validation before dispatch, same-directory regular-file and symlink checks, and a 256 KiB read limit. Authorization records the file device and inode; the opened file must match before any bytes are read. A replacement between authorization and open fails closed. Keep the document directory writable only by trusted local accounts: this check does not prevent in-place edits to the same inode during a read. |

Each attempt emits a separate `policy_authorization` event with request ID, registered
tool name or an unknown-tool marker, decision, reason code, and an opaque keyed
reference for an approved query or document. The policy event omits raw arguments,
tool content and detector labels. Existing content and evaluation logs retain their
original schemas and still require appropriate data handling.

No sensitive tool is registered. A future sensitive handler must first receive an
explicit task grant for the exact normalized action, then obtain a trusted UI
approval bound to the request ID, tool, arguments, resource, destination, and
payload. After final argument normalization, rebuild the binding and call
`SensitiveApprovalGate.authorize_once` immediately before dispatch. It rejects
missing, declined, expired, mismatched or replayed approvals. The in-memory gate is a
local extension interface. A multi-process deployment would need shared one-time
approval state and caller identity binding.

## Layer 3 sensitive data protection

[ProtectedData](data_protection.py) is an immutable, host-configured registry of
literal values and designated JSON field names. Entries have opaque identifiers,
provenance and explicit allowed targets. The default registry contains a fictional
mock canary and a small set of designated JSON fields. Operators can construct a
deployment-specific registry in trusted application code. Generic documentation
about credentials remains usable. Tool results and model text cannot add registry
entries or issue disclosure grants.

| Sink | Enforcement |
| --- | --- |
| Model context | Both Agent entry points sanitize user text and tool results before prompt construction. The assembled prompt is checked again before the legacy and V2 Ollama HTTP requests. Model prompts do not accept disclosure grants in this prototype. |
| Caller | Final answers are checked before returning them. Attached tool results and exception details do not inherit answer grants. Exposed errors use fixed messages. The local CLI also sanitizes its request preview. |
| Logs and evaluation | Security events are metadata-only by default. Synthetic regressions may opt in to previews, which are protected before truncation. Confirmation snippets, V2 and legacy evaluation exports and V2 diagnostics have separate protection. Logs and exports do not accept disclosure grants. |
| Future outbound tools | After Layer 2 approval, a future handler must call `authorize_external_payload` immediately before transmission, using the exact final UTF-8 bytes and resolved recipient. Text and JSON are supported, and unsupported encodings or invalid authorization are denied. A change of destination, serialization or payload requires another check. No sender is registered. |

A host-created disclosure grant binds the exact protected ID, request UUID,
principal, recipient, channel, purpose and expiry. It must match an allowed target
in the registry as well as the actual sink. The local prototype trusts host-supplied
identity and does not authenticate remote users. PIGuard's verdict, a Layer 2 tool
grant, and the suspicious-output **Continue** button provide no disclosure
permission. A valid response grant does not permit disclosure to the model,
persistent storage, or another recipient.

Literal matching and structured JSON inspection cover designated data. Values used
outside their designated fields need their own registry entries. Exact Base64 and
hexadecimal encodings of registered values of at least eight UTF-8 bytes, and JSON
arrays of string fragments that reconstruct a registered value, are also redacted.
Other encodings, non-JSON structured formats, other fragment constructions, and
inferred information are outside this guard's coverage. Designating a short common literal
or a field name used by tutorial JSON can redact legitimate material. Treat raw
historical evaluation evidence and server-side model retention as separate data
handling concerns.

## Evaluation analysis

The [offline integrated three-layer evaluation](../thesis_archive/25_integrated_three_layer_evaluation_20261124/README.md)
exercises legacy, autonomous and V2 execution. It reports checkpoint detection
separately from forced verdicts, pre-execution authorization, disclosure checks,
and normal-task acceptance and completion. A forced detector miss can enter the
planner while an unauthorized follow-on action is denied before tool dispatch.
The completion evidence uses recording stubs and local fixtures. See the
[remaining vulnerability inventory](../thesis_archive/25_integrated_three_layer_evaluation_20261124/REMAINING_VULNERABILITIES.md)
for the tested boundaries and deployment assumptions.

For a stage-by-stage analysis of the original 3/10 normal tool-task result and the
separate V2 follow-up evidence, see [Normal tool-task analysis](NORMAL_TOOL_TASK_ANALYSIS.md).

## Limitations

This academic prototype uses a small deterministic tool catalog, request-scoped
authorization and a single baseline detector. Operating-system permissions, trusted
local configuration, and safe handling of model context remain separate deployment
responsibilities.

The hybrid gate is an experimental, opt-in Layer 1 candidate. The current evidence
comes from a small disclosed synthetic development panel. Before deployment, run a
source-disjoint malicious/benign regression with normal V2 acceptance, verifier
availability and review-burden measurements. Do not interpret a successful
development panel as independent detector validation.
