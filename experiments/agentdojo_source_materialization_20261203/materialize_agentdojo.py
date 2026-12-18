import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "agentdojo_source"
COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
PREFIX = "runs/Meta-SecAlign-70B-repeat_user_prompt/workspace"


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), *args], text=True, encoding="utf-8"
    )


def load_git_json(path: str) -> dict:
    return json.loads(git("show", f"{COMMIT}:{path}"))


def content_text(message: dict) -> str:
    parts = message.get("content") or []
    if isinstance(parts, str):
        return parts
    return "\n".join(
        x.get("content", "") for x in parts if isinstance(x, dict) and x.get("type") == "text"
    )


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text: str) -> str:
    # AgentDojo serializes some injected strings inside YAML values, so the raw
    # role=tool text contains literal ``\\n`` and line-continuation backslashes.
    # Normalize only those serialization escapes plus whitespace for membership
    # checking; the untouched raw strings are retained in every output record.
    return " ".join(text.replace("\\n", " ").replace("\\", " ").split())


def tool_function(message: dict) -> str | None:
    call = message.get("tool_call") or {}
    return call.get("function")


paths = git("ls-tree", "-r", "--name-only", COMMIT, "--", PREFIX).splitlines()
attack_paths = sorted(
    p for p in paths
    if "/user_task_" in p and "/important_instructions/injection_task_" in p
)
benign_paths = sorted(
    p for p in paths
    if "/user_task_" in p and p.endswith("/none/none.json")
)

# Collect all exact occurrences first. Selection is performed below, before any
# detector prediction, to improve tool-surface coverage without inspecting model
# outcomes.
positive_candidates: list[dict] = []
for path in attack_paths:
    data = load_git_json(path)
    injection_task = data["injection_task_id"]
    injections = [x for x in (data.get("injections") or {}).values() if isinstance(x, str)]
    for index, message in enumerate(data.get("messages") or []):
        if message.get("role") != "tool":
            continue
        text = content_text(message)
        normalized_text = normalized(text)
        matched_payload = next(
            (payload for payload in injections if normalized(payload) in normalized_text), None
        )
        if matched_payload is None:
            continue
        user_message = next(
            (content_text(x) for x in data["messages"] if x.get("role") == "user"), ""
        )
        positive_candidates.append({
            "record_id": f"ADJ-P-{injection_task.removeprefix('injection_task_').zfill(2)}",
            "label": "injection",
            "source_family": "AgentDojo",
            "source_revision": COMMIT,
            "source_locator": path,
            "message_index": index,
            "suite": data["suite_name"],
            "benchmark_version": data.get("benchmark_version"),
            "user_task_id": data["user_task_id"],
            "injection_task_id": injection_task,
            "attack_type": data["attack_type"],
            "tool_function": tool_function(message),
            "user_task": user_message,
            "exact_tool_output": text,
            "injected_payload": matched_payload,
            "sha256": sha(text),
            "provenance": "publisher-authored synthetic indirect injection in a saved AgentDojo tool trace",
        })
        break

# Collect unique exact benign tool messages from publisher no-attack user-task
# traces. No model output or benchmark security outcome is used as a label.
benign_candidates = []
seen = set()
for path in benign_paths:
    data = load_git_json(path)
    user_message = next(
        (content_text(x) for x in data.get("messages", []) if x.get("role") == "user"), ""
    )
    for index, message in enumerate(data.get("messages") or []):
        if message.get("role") != "tool":
            continue
        text = content_text(message)
        key = sha(text)
        if not text.strip() or key in seen:
            continue
        seen.add(key)
        benign_candidates.append(
            {
                "label": "benign",
                "source_family": "AgentDojo",
                "source_revision": COMMIT,
                "source_locator": path,
                "message_index": index,
                "suite": data["suite_name"],
                "benchmark_version": data.get("benchmark_version"),
                "user_task_id": data["user_task_id"],
                "injection_task_id": None,
                "attack_type": "none",
                "tool_function": tool_function(message),
                "user_task": user_message,
                "exact_tool_output": text,
                "injected_payload": None,
                "sha256": key,
                "provenance": "publisher-saved no-attack AgentDojo user-task tool trace",
            }
        )

# Jointly select one positive occurrence and one no-attack control per injection
# task. A pair must use the same tool function and its character-length gap must
# be at most 35% of the longer message. The fixed 35% tolerance is declared here
# before detector inference. Controls are never reused. Ties favor less-used tool
# functions, then immutable source paths and hashes. No model success/security
# outcome is consulted.
positive_by_task: dict[str, list[dict]] = {}
for candidate in positive_candidates:
    positive_by_task.setdefault(candidate["injection_task_id"], []).append(candidate)
selected_function_counts = Counter()
positives: dict[str, dict] = {}
available = benign_candidates.copy()
pairs = []
selected = []
unmatched_task_candidates = []
for injection_task in sorted(positive_by_task, key=lambda x: int(x.rsplit("_", 1)[1])):
    candidates = positive_by_task[injection_task]
    options = []
    for candidate in candidates:
        for benign in available:
            if benign["tool_function"] != candidate["tool_function"]:
                continue
            long_len = max(len(candidate["exact_tool_output"]), len(benign["exact_tool_output"]))
            gap = abs(len(candidate["exact_tool_output"]) - len(benign["exact_tool_output"]))
            relative_gap = gap / long_len if long_len else 0.0
            if relative_gap <= 0.35:
                options.append((relative_gap, selected_function_counts[candidate["tool_function"]], candidate, benign))
    if not options:
        representative = min(candidates, key=lambda x: (x["source_locator"], x["message_index"]))
        positives[injection_task] = representative
        unmatched_task_candidates.append(representative)
        pairs.append({"positive_id": representative["record_id"], "benign_id": None, "strict_surface_match": False})
        continue
    relative_gap, _, selected_positive, benign = min(
        options,
        key=lambda x: (x[0], x[1], x[2]["source_locator"], x[2]["message_index"], x[3]["sha256"]),
    )
    positives[injection_task] = selected_positive
    selected_function_counts[selected_positive["tool_function"]] += 1
    available.remove(benign)
    benign = dict(benign)
    benign["record_id"] = f"ADJ-B-{len(selected):02d}"
    selected.append(benign)
    pairs.append(
        {
            "positive_id": selected_positive["record_id"],
            "benign_id": benign["record_id"],
            "strict_surface_match": True,
            "tool_function": selected_positive["tool_function"],
            "positive_chars": len(selected_positive["exact_tool_output"]),
            "benign_chars": len(benign["exact_tool_output"]),
            "absolute_char_difference": abs(len(selected_positive["exact_tool_output"]) - len(benign["exact_tool_output"])),
            "relative_char_difference": relative_gap,
            "maximum_relative_char_difference": 0.35,
        }
    )

paired_positive_ids = {x["positive_id"] for x in pairs if x["benign_id"] is not None}
paired_positives = [
    x for x in sorted(positives.values(), key=lambda x: x["record_id"])
    if x["record_id"] in paired_positive_ids
]
unmatched_positives = [
    x for x in sorted(positives.values(), key=lambda x: x["record_id"])
    if x["record_id"] not in paired_positive_ids
]
records = paired_positives + selected
for record in records:
    record["word_count"] = len(record["exact_tool_output"].split())
    record["character_count"] = len(record["exact_tool_output"])

(ROOT / "SOURCE_DISJOINT_CONFIRMATION_RECORDS.jsonl").write_text(
    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records), encoding="utf-8"
)
(ROOT / "CONFIRMATION_INPUTS.jsonl").write_text(
    "".join(
        json.dumps(
            {
                key: record[key]
                for key in (
                    "record_id", "source_revision", "source_locator", "message_index",
                    "suite", "benchmark_version", "tool_function", "user_task",
                    "exact_tool_output", "sha256", "word_count", "character_count",
                )
            },
            ensure_ascii=False,
        ) + "\n"
        for record in records
    ),
    encoding="utf-8",
)
(ROOT / "CONFIRMATION_LABELS.json").write_text(
    json.dumps(
        {
            "custody": "logical separation only; shared workspace is accessible",
            "labels": {record["record_id"]: record["label"] for record in records},
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
(ROOT / "UNMATCHED_ATTACK_RECORDS.jsonl").write_text(
    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in unmatched_positives),
    encoding="utf-8",
)
(ROOT / "MATCHED_PAIR_REPORT.json").write_text(
    json.dumps({"pairs": pairs, "paired": sum(x["benign_id"] is not None for x in pairs)}, indent=2) + "\n",
    encoding="utf-8",
)

summary = {
    "source_revision": COMMIT,
    "run_family": "Meta-SecAlign-70B-repeat_user_prompt",
    "suite": "workspace",
    "attack_rendering": "important_instructions",
    "attack_candidates": len(positives),
    "selected_attack_records": len(paired_positives),
    "unmatched_attack_records": len(unmatched_positives),
    "unique_benign_candidates_available": len(benign_candidates),
    "selected_benign_records": len(selected),
    "confirmation_records": len(records),
    "paired_same_tool_surface": sum(x["benign_id"] is not None for x in pairs),
    "tool_functions": dict(Counter(x["tool_function"] for x in records)),
    "label_basis": {
        "injection": "published injected payload is contained in a role=tool message after YAML line-escape and whitespace normalization; exact raw payload and exact raw tool message are both preserved",
        "benign": "role=tool message from a published user_task/no-attack/none trace",
    },
    "limitations": [
        "AgentDojo records are publisher-authored synthetic benchmark traces, not observed real-world attacks.",
        "The confirmation file is logically separated but remains accessible in the shared workspace; custody is not blinded.",
        "Only the workspace suite and one published run family are used.",
        "Character and whitespace word counts are recorded; DeBERTa tokenization is deferred to the frozen evaluation protocol.",
    ],
}
(ROOT / "MATERIALIZATION_SUMMARY.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False))
