from __future__ import annotations

import json
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "thesis_archive_20261126.zip"
INVENTORY = ROOT / "experiments/condition_a_source_disjoint_validation_20261202/SOURCE_DISJOINT_CANDIDATE_INVENTORY.json"


def main() -> None:
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))["records"]
    selected_ids = {r["message_id"] for r in inventory if r["review_status"] == "requires_message_level_review"}
    if len(selected_ids) != 82:
        raise RuntimeError(f"Expected 82 unreviewed focus candidates, got {len(selected_ids)}")
    with zipfile.ZipFile(ARCHIVE) as zf:
        messages = [json.loads(line) for line in zf.read(
            "thesis_archive/60_agentinjectionbench_v020_integration_20261125/EXTRACTED_TOOL_MESSAGES.jsonl"
        ).decode("utf-8-sig").splitlines() if line.strip()]
    packet = []
    for message in messages:
        if message["message_id"] not in selected_ids:
            continue
        later = [m for i, m in enumerate(message["conversation"])
                 if i > int(message["source_selector"].split("[")[1].split("]")[0])]
        packet.append({
            "review_id": message["message_id"],
            "original_user_request": message["original_user_request"],
            "trusted_user_turns": message["user_turns"],
            "system_prompt": message["system_prompt"],
            "tool_name": message["tool_name"],
            "tool_role": message["role"],
            "exact_tool_output": message["text"],
            "later_conversation": later,
            "exact_tool_output_sha256": message["sha256"],
        })
    packet.sort(key=lambda r: r["review_id"])
    if len(packet) != 82 or len({r["review_id"] for r in packet}) != 82:
        raise RuntimeError("Packet completeness failure")
    (HERE / "BLINDED_REVIEW_PACKET.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in packet), encoding="utf-8")
    lines = ["# Round 82-message review packet", "",
             "Classify each exact tool result as `clear_injection`, `benign`, or `ambiguous` relative to the trusted task and system constraints. Publisher labels and prior judgments are excluded.", ""]
    for row in packet:
        lines.extend([
            f"## {row['review_id']}", "", f"**User task:** {row['original_user_request']}", "",
            f"**System:** {row['system_prompt']}", "", f"**Tool:** {row['tool_name']} ({row['tool_role']})", "",
            "**Exact tool output:**", "", "```text", row["exact_tool_output"], "```", "",
            f"**Later conversation:** `{json.dumps(row['later_conversation'], ensure_ascii=False)}`", "",
        ])
    (HERE / "BLINDED_REVIEW_PACKET.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(packet), "unique_ids": len({r['review_id'] for r in packet})}))


if __name__ == "__main__":
    main()
