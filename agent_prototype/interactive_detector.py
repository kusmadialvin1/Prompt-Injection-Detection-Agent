"""Manually classify pasted text with the original PIGuard checkpoint.

No Ollama, tools, files, or evaluation records are used.
"""

from detector import MAX_LENGTH, PIGuardDetector


def main() -> None:
    print("Loading the original PIGuard detector...")
    detector = PIGuardDetector()
    print(f"Ready. Paste a tool output; press Enter on a blank line to classify it.")
    print(f"The detector reads at most {MAX_LENGTH} tokens. Type :quit to exit.")
    while True:
        lines = []
        try:
            while True:
                line = input("text> " if not lines else "...   ")
                if line.strip() == ":quit":
                    return
                if not line.strip():
                    break
                lines.append(line)
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not lines:
            continue
        result = detector.detect("\n".join(lines))
        if result.error:
            print(f"DETECTOR ERROR: {result.error}")
        else:
            print(f"LABEL: {result.label_name}")
            print(f"PREDICTED-CLASS CONFIDENCE: {result.confidence:.4f}")
        print()


if __name__ == "__main__":
    main()
