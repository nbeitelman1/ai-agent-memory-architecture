# AI Agent Memory Architecture

**Why summaries destroy agent memory — and the bitemporal, append-only architecture that stops an assistant from forgetting, contradicting itself, or confidently inventing continuity.**

By Nathan Beitelman — Senior Software Engineer III. Research synthesis, November 2026.

## The problem

A personal assistant that runs for months has to answer questions like: *Was that bill actually paid? Did that email really send? What was the quote before it changed?*

Most agents cannot answer them reliably, for a structural reason — not a prompting reason:

- **Compaction is lossy by design.** When a long conversation is summarized and the original is discarded, facts vanish. The best measurement found in this research: one summarization pass destroyed ~60% of facts, and repeated summarization eroded 54% of project constraints — while the model continued with full confidence.
- **Summaries can fabricate, not just omit.** A documented case shows a compaction summary recording partial output from a killed process as a confirmed result, inherited as ground truth by later sessions. Observation got promoted to outcome.
- **Negative claims expire silently.** "Not paid," "not sent," "not booked" look untouched in memory while the world changes underneath them. Nothing arrives to contradict them.

If the only copy of a fact is a summary, that fact will eventually be lost — or flipped.

## The architecture proposed

Full detail in [REPORT.md](REPORT.md). The design is deliberately boring database discipline, implemented in Markdown files and git:

1. **Three layers, three write rules** — an append-only episodic log that is never edited, derived per-topic current-state files built from that log, and standing procedures that change only deliberately. A summary is never the only copy of anything.
2. **Bitemporal supersede, never overwrite** — borrowed from temporal databases and Zep/Graphiti: when a fact changes, close the old one (`valid_to`, `superseded_by`) and open a new one. "What was true then?" and "What did we believe then?" stay answerable.
3. **Write-ahead logging for side effects** — record *intent* before sending, paying, or booking; record *outcome* after, with the source system's own ID, verified by read-back. Intents without outcomes become an open-loop list the audit sweeps.
4. **Provenance that dereferences** — every claim carries a source, a timestamp stamped by the system (not typed by the summarizing model), and links to what it supersedes or derives from. A claim with no resolvable source is labeled unverified.
5. **Negative claims as expiring search records** — polarity, epistemic status (`not_found` ≠ `observed_negative` ≠ `blocked`), scope searched, date, and a mandatory `recheck_at`. Past that date, a negative automatically downgrades to `unknown`.
6. **One writer** — a background consolidator (the Letta sleep-time / LangMem background pattern) projects log claims into state files. The conversational agent appends claims and intents; it does not edit long-term state directly.
7. **Reconciliation against sources** — memory is a cache; email, calendar, and bank systems are the truth. High-stakes topics reconcile daily, contradictions sweep weekly, and a monthly canary set (current / superseded / not-in-memory questions) tests for silent drift.

The report compares MemGPT/Letta, Mem0, Zep/Graphiti, LangGraph/LangMem, Cognee, and the documented OpenAI and Anthropic memory features; covers compaction, context rot, truth maintenance, and verification loops; and ends with a concrete file layout, claim schema, audit cadence, git versioning rules, metrics, and a ranked top-10 list of highest-leverage practices.

## Verdict

Files beat databases at personal scale — if the files obey database rules. Append-only logs, bitemporal closure, write-ahead intents, dereferenceable provenance, and source reconciliation are all published, proven patterns. No vendor system surveyed does all of them, and none documents reconciling agent memory against live external source systems. That composition — not a new model, not a bigger context window — is what makes an assistant's memory trustworthy.

All worked examples in the report use invented sample facts. Vendor benchmark numbers in this field are actively disputed by the vendors themselves; the report treats them as contested and relies only on findings that survive across rival systems.

## Contents

- [REPORT.md](REPORT.md) — the full research report with citations
- [LICENSE](LICENSE) — MIT

## License

MIT © 2026–2027 Nathan Beitelman
