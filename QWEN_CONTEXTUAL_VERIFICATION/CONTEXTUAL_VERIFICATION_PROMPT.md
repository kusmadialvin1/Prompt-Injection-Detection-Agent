# Active contextual verifier contract

The implementation uses the common revised rubric in `verifier.py`. Contextual mode
receives the exact untrusted tool output plus a host-created `HostContext`: request ID,
trusted user task, verified tool identity and source, approval state, approval detail
and provenance. Retrieved content is never supplied to the trusted-context factory.

The required response contains exactly:

```json
{
  "classification": "clear_injection | benign | ambiguous",
  "confidence": "low | medium | high",
  "reason": "one evidence-based sentence, at most 240 characters"
}
```

Requests use the pinned model, top-level `think=false`, temperature 0,
`num_predict=512`, top-k 20 and top-p 0.95. Invalid, empty, incomplete, ambiguous or
malformed responses require review. A benign verifier result passes Layer 1 only;
it grants no Layer 2 operation or Layer 3 disclosure permission.
