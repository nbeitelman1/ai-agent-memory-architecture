# Durable Long-Term Memory for LLM Personal-Assistant Agents
## How to stop a file-based personal AI from losing or contradicting facts about email, messages, money, a house purchase, health appointments, and multi-month projects

*Research date: 21 November 2026. Method: primary papers and vendor engineering/docs first (MemGPT, Zep/Graphiti, Mem0 papers; Anthropic, OpenAI, Letta, LangChain, Claude Code docs — several read in full), then practitioner write-ups. Every load-bearing claim is cited inline. Vendor benchmark numbers in this field are actively disputed (see §1.7) — treat all cross-vendor scores as contested, not settled.*

## Summary

The literature converges on one architectural sentence: **never let a summary be the only copy of anything.** Every durable system that works — Graphiti, Letta, LangGraph, Claude Code, even OpenAI's 2026 ChatGPT memory — separates (a) an **append-only, verbatim episodic record** that is never rewritten, from (b) **derived, curated current-state** that is built from that record, carries provenance and validity dates, and can be rebuilt or rolled back, from (c) **standing procedures/rules** that change rarely and only deliberately. Facts are not overwritten when they change; they are **closed** (given an end-validity date) and superseded by a new fact linked to the old one — the bitemporal pattern from temporal databases (valid-time vs transaction-time) that Graphiti imports wholesale into agent memory.

Compaction (summarizing a long context into a shorter one and discarding the original) is the single most dangerous operation in a long-running agent. The best current measurement — a March 2026 preprint, not yet peer-reviewed, but consistent with older benchmark data — finds one summarization pass destroys ~60% of facts and repeated ("cascading") compaction erodes 54% of project constraints *while the model continues with full confidence*. A second documented case shows a compaction summary recording output from a killed process as a confirmed result, inherited as ground truth by later sessions. The fixes are boring database discipline applied to files: write-ahead logging (record intent *before* a side effect, checkpoint *after*), externalized structured state instead of prose summaries, hierarchical summaries that always keep pointers down to raw leaves, and periodic reconciliation of memory against the source systems (Gmail, calendar, bank) — because a memory claim is a *claim*, and the source system is the truth.

For negative claims ("I have NOT emailed X", "this bill is unpaid", "no appointment is booked") the knowledge-representation literature is unambiguous: absence of a record is not evidence of absence (open-world assumption). A negative claim is really a claim about a *search* — what was searched, over what scope, when, and how completely — and it expires silently as the world changes. It must be stored with its search scope, timestamp, and a re-check date, or not stored as a fact at all.

The practical synthesis in §6 specifies a Markdown-on-a-VM architecture that implements all of this with files and git: dated append-only claim logs (the hourly consolidator's only write target), per-topic current-state files that are *derived views* with bitemporal frontmatter per claim, a small always-loaded index in the Claude Code `MEMORY.md` style (first ~200 lines / 25 KB), procedural rules kept separate from facts, a write-ahead "intent" line before any external side effect, and a layered audit cadence (hourly lint, daily source reconciliation for money/health/house topics, weekly contradiction sweep, monthly sampled re-verification) with git giving free rollback, diff-based audit, and off-VM backup.

---

## Findings

### 1. Production Memory Systems

#### 1.0 Comparison table

| System | Storage layers | Write path | Update / supersede | Contradiction handling | Verbatim vs summarized | Retrieval |
|---|---|---|---|---|---|---|
| **MemGPT / Letta** | Core blocks (in-context) · Recall (full history) · Archival (vector) · MemFS (git-backed Markdown, newer) | Agent self-edits via tools; or separate sleep-time agent edits core | `core_memory_replace` overwrites a span; archival is insert/search (no structured supersede) | Largely the agent's responsibility; no automatic temporal invalidation in classic design | Recall = verbatim history; core/archival = agent-written prose (curated, lossy by design) | Semantic search over archival; `conversation_search` over recall; MemFS files by name/description + optional search |
| **Mem0** | Vector store (+ optional graph, Mem0g) + SQL history DB; scopes: user / session / agent / org | LLM extraction from message pair + rolling summary + recent messages | Paper (2025): LLM picks ADD / UPDATE / DELETE / NOOP vs top-10 similar. **2026 algorithm: single-pass ADD-only** — nothing auto-updated/deleted; corrections are explicit API calls | Paper: LLM adjudicates at write time. 2026: deferred to retrieval ranking (newer fact ranked higher); Mem0g soft-invalidates graph edges vs base hard delete | Stores extracted short facts, **not** verbatim transcripts (unless `infer=False`) | Hybrid semantic + BM25 + entity overlap; temporal metadata scored at retrieval |
| **Zep / Graphiti** | Episode subgraph (raw) · Semantic entity subgraph (entities + fact edges) · Community subgraph (cluster summaries); Neo4j | Episode ingestion → LLM entity/fact extraction + resolution | **Invalidation, never deletion:** old edge gets `t_invalid` = new edge's `t_valid`; four timestamps per edge | Explicit: LLM compares new edge vs semantically related edges; temporally overlapping contradictions invalidate the older; newer information prioritized on transaction timeline | Episodes verbatim and non-lossy; facts are extracted triples + natural-language fact string; communities are summaries | Cosine + BM25 + graph BFS fused, RRF/MMR/cross-encoder reranking; **no LLM calls in search**; facts returned *with their valid date ranges* |
| **LangGraph / LangMem** | Checkpointer (per-thread state) · BaseStore (namespace + key → dict, cross-thread) | Hot-path tools (agent decides in-conversation) or background memory manager via ReflectionExecutor | Manager LLM decides create/update/delete against existing store entries; deletes opt-in (`enable_deletes=False` default) | LLM-mediated merge at write time; no temporal model | Developer's choice: profile (curated facts), collection (episodes as few-shot records), or prompt (procedures) | Semantic search over BaseStore; namespace scoping by user |
| **Cognee** | Relational (metadata) + vector (LanceDB default) + graph (Kuzu default); datasets as isolation unit | `add()` → `cognify()` (classify, chunk, extract entities/relations, summarize; optional ontology grounding, temporal cognify) → `memify()`/`improve()` | Prune stale nodes, reweight edges by feedback, derive new facts; **no documented bitemporal supersede** (independent code audit: version is a monotonic counter) | Weakest documented of the six: deduplication during cognify; no explicit contradiction/invalidation semantics found | Raw data retained as dataset + chunks; graph is derived; summaries are one search type among ~14 | 13–14 search types incl. `GRAPH_COMPLETION`, `CHUNKS`, `SUMMARIES`, `TEMPORAL`; rule-based query routing |
| **OpenAI ChatGPT** | Saved memories (explicit list) → + chat-history reference (2025) → Dreaming V3 synthesized memory + user-visible memory summary (2026) | Originally only in-conversation on strong cues; now background "dreaming" synthesis across many conversations | Automatic background revision, incl. time-based revision (future trip → past trip); user can edit the summary | OpenAI explicitly names stale/contradictory saved memories ("training for a marathon" + "sprained my ankle") as the failure Dreaming was built to fix; mechanism undisclosed | Synthesized summary is what the user sees; underlying storage undisclosed — **marketing-level detail only** | Injected into context at conversation start; internals undisclosed |
| **Anthropic Claude (consumer) / Claude Code** | Consumer: per-topic memory entries + separate per-Project memory + past-chat search. Claude Code: `CLAUDE.md` files + auto-memory directory | Consumer: topics saved *during* chat, not post-hoc summarized. Code: human writes CLAUDE.md; Claude writes auto-memory topic files | Topic edited in place (user- or Claude-initiated); auto-memory index pruned when near limits; no temporal/supersede semantics | Docs warn contradictory instructions across files → Claude "may pick one arbitrarily"; `/doctor prompt-audit` finds conflicts/outdated entries | Plain Markdown files, fully user-readable/editable — the most inspectable design shipped at scale | Always-loaded: CLAUDE.md hierarchy + first 200 lines / 25 KB of `MEMORY.md` index; topic files and path-scoped rules loaded on demand |

#### 1.1 MemGPT / Letta — memory as an operating system

The MemGPT paper (Packer et al., UC Berkeley, arXiv:2310.08560, Oct 2023) introduced **virtual context management**: the context window is RAM, external stores are disk, and the LLM itself pages information in and out via function calls. Main context is partitioned into read-only system instructions, a read/write working context, and a FIFO message queue; outside it sit **recall storage** (the complete message history) and **archival storage** (an arbitrary-length read/write database).

Letta, the production descendant, makes this three explicit tiers:

- **Core memory** — named **memory blocks** (label, description, value, character limit) rendered into the prompt on every turn. Defaults are `human` (facts about the user) and `persona` (the agent's self-concept); custom blocks for task state, projects, or safety rules are normal. The agent edits them with `core_memory_append` / `core_memory_replace`.
- **Recall memory** — the full conversation history, persisted automatically, searchable via `conversation_search`, not loaded by default.
- **Archival memory** — a flat vector store the agent writes with `archival_memory_insert` and queries with `archival_memory_search`. No graph structure, no automatic pruning or summarization of archival content is documented; the bound applies only to what sits in context.

Two later Letta developments matter most for a file-based personal assistant:

1. **Sleep-time compute** (Letta blog, 21 Apr 2025, *verified live*; paper arXiv:2504.13171). A sleep-time-enabled agent is actually two agents: the primary agent *loses* its core-memory edit tools; a separate background agent — which can be a stronger, slower model because it is not latency-bound — holds those tools and rewrites the primary's core memory asynchronously, turning "raw context" into "learned context." Letta's stated reasons map directly onto personal-assistant failure modes: in the original design memory management competed with conversation in one agent (slower, less reliable), and incremental in-conversation memory formation "may become messy and disorganized over time," whereas a sleep-time agent "can continuously improve" the memory into "clean, concise, and detailed" form. This is the closest production analogue to the hourly consolidator in §6 — with the crucial design decision that *the conversational agent does not edit long-term memory at all*.
2. **MemFS** (Letta Code, 2026). Memory becomes a **git-backed filesystem** of Markdown files with YAML frontmatter at `~/.letta/agents/<agent-id>/memory`: files under `system/` are loaded into the system prompt every turn; files outside are discoverable through a memory tree (name/description visible) but loaded only when relevant; **every memory edit is a git commit**, giving full version history and revert. Letta also reports that a plain filesystem-tools agent (GPT-4o-mini searching a conversation file) scored 74.0% on LoCoMo vs 68.5% reported for Mem0's graph variant — a vendor claim in a disputed benchmark ecosystem (see §1.7), but directionally important: at personal-assistant scale, files + search are competitive with specialized memory databases.

*Contradiction handling is Letta's weak point:* supersession is whatever the agent (or sleep-time agent) decides to do with `core_memory_replace`. There is no temporal validity model and no automatic invalidation of stale archival passages. Provenance is the recall log itself.

Sources: MemGPT paper arXiv:2310.08560; Letta sleep-time blog https://www.letta.com/blog/sleep-time-compute/ (*verified live* 2026-11-21); Letta MemFS as documented in https://github.com/carsteneu/ai-memory-comparison/blob/HEAD/evidence/letta.md and survey https://github.com/bchabros/garmin-coach/issues/55 (index).

#### 1.2 Mem0 — extraction + LLM-adjudicated update, then a retreat to ADD-only

Mem0 (Chhikara et al., arXiv:2504.19413, Apr 2025) is a memory *layer* between app and LLM with a two-phase pipeline:

- **Extraction.** Inputs are the latest message pair, a rolling conversation summary (refreshed asynchronously), and the *m* most recent messages. An LLM extracts a concise set of candidate facts.
- **Update.** Each candidate is compared against the top *s* = 10 most similar stored memories; the LLM, via tool calls, chooses **ADD, UPDATE, DELETE, or NOOP** for each. The LLM *is* the conflict classifier — there is no separate rule engine.

**Mem0g**, the graph variant, additionally extracts entity–relation triplets into a labeled directed graph (Neo4j etc.), with embedding-based entity resolution. A telling asymmetry noted in paper analyses: Mem0g *preserves invalidated edges* (soft delete) while base Mem0 *hard-deletes* contradicted flat facts — the graph variant accidentally reinvented a piece of temporal modeling.

Memories are scoped (`user_id`, `agent_id`, `run_id` — user / agent / session levels, plus org in the platform), and every mutation is recorded in a SQLite **history** DB (`previous_value`, `new_value`, action, timestamps), exposed via `history(memory_id)`. That history table is Mem0's provenance mechanism: per-fact, not per-source — a history entry tells you a fact *changed*, not *which message or document* justified either version.

**The 2026 change is the most instructive data point in this section.** Mem0's current documented algorithm is **single-pass and ADD-only**: one LLM call extracts facts; nothing is automatically updated or deleted. If the user moves from Austin to Seattle, the new fact is stored *next to* the old one and retrieval ranking is expected to surface the current one; corrections require an explicit `update`/`delete` call. Mem0's own evaluation docs attribute large temporal-reasoning gains (+42 points on LongMemEval temporal in their internal comparison) to ADD-only *preserving chronological context that the UPDATE/DELETE model destroyed*. In other words, the production system that pioneered LLM-adjudicated write-time conflict resolution moved away from it because write-time deletion was destroying information retrieval later needed. Mem0 also now extracts explicit temporal metadata per memory — event time, ongoing vs completed, precision, and a type taxonomy that includes **`absence`** as a first-class memory type (see §3.4).

Retrieval is hybrid: semantic similarity + BM25 keyword + entity overlap, with temporal-intent scoring. Verbatim transcripts are *not* kept by default (`infer=False` stores raw messages only if asked) — Mem0 is a pure derived-fact store, which is precisely why its history DB matters and why it cannot answer "show me exactly what was said."

Sources: Mem0 paper arXiv:2504.19413; 2026 ADD-only design and history model via https://aiagentmemory.org/articles/what-is-mem0-ai/ and Mem0 evaluation docs https://github.com/mem0ai/mem0/blob/HEAD/docs/core-concepts/memory-evaluation.mdx (index; vendor-reported scores, see §1.7).

#### 1.3 Zep / Graphiti — the temporal knowledge graph (strongest truth-maintenance design)

Zep (Rasmussen et al., arXiv:2501.13956, Jan 2025 — *read in full, verified live*) is a memory service whose engine, Graphiti, is the only system here built around **explicit bitemporal truth maintenance**. Its graph has three hierarchical subgraphs:

- **Episode subgraph (𝒢e)** — raw inputs (messages, text, JSON) stored **non-lossily**, each with a reference timestamp `t_ref`. This is the audit trail.
- **Semantic entity subgraph (𝒢s)** — entities resolved against existing nodes, and **facts as edges** between them (triple + natural-language fact string + embedding).
- **Community subgraph (𝒢c)** — clusters of strongly connected entities (label propagation, chosen for cheap dynamic extension; periodic full refreshes admitted necessary) with high-level summaries, after GraphRAG.

**Bitemporal model.** Every fact edge carries four timestamps: `t_valid` / `t_invalid` on the event timeline *T* (when the fact was true in the world) and `t'_created` / `t'_expired` on the transaction timeline *T′* (when the system learned / superseded it). Relative dates ("two weeks ago") are resolved against the episode's `t_ref` during temporal extraction.

**Contradictions → invalidation, never deletion.** On ingestion, an LLM compares each new edge against semantically related existing edges (search constrained to edges between the same entity pair for deduplication). When a temporally overlapping contradiction is found, the old edge's `t_invalid` is set to the new edge's `t_valid`; on the transaction timeline, new information is consistently prioritized. The old fact remains queryable: "where did Alice live in 2024?" and "what did we believe in March?" are both answerable — the exact queries a personal assistant needs for a house purchase or a disputed bill.

**Provenance.** Episodes and derived edges maintain **bidirectional indices**, so any semantic fact can be traced to its source episode(s) "for citation or quotation." The paper is honest that this traceability was *not directly examined in its experiments* — the mechanism exists; its accuracy is unmeasured there.

**Retrieval deliberately avoids LLMs.** Search = cosine similarity + Okapi BM25 + breadth-first graph traversal; reranking = reciprocal rank fusion, maximal marginal relevance, an episode-mentions reranker (frequently mentioned facts surface more easily — a recency/importance analogue), node-distance, and optional cross-encoders. The constructor returns facts **with their valid date ranges** (`FACT (Date range: from – to)`), so the consuming LLM sees temporality rather than having to infer it. Reported results: DMR 94.8% vs MemGPT 93.4% (GPT-4-turbo); LongMemEval_s 63.8% (GPT-4o-mini) and ~71.2% (GPT-4o) vs full-context baselines of 55.4% / 60.2%, with latency cut from ~29–31 s to ~3.2 s by retrieving ~1.6k tokens instead of 115k. Note also the paper's own DMR table: **recursive summarization scored 35.3%** — the worst baseline by far (see §2).

*Caveats from independent code audits:* Graphiti versions **edges**, not node properties — entity summaries are mutable current-state and unversioned (confirmed by maintainer Daniel Chalef, per https://github.com/ruihaomei/aptuni/blob/HEAD/docs/research/upstream/graphiti.md). Facts are extracted from every episode immediately, with no promotion gate; quality rests on dedup + LLM contradiction prompts. And Zep deprecated its open-source Community Edition in April 2025 — self-hosting means running Graphiti + Neo4j yourself.

Sources: Zep paper https://arxiv.org/pdf/2501.13956 (*verified live*); deep dives https://github.com/a7um/agentmemorybook/blob/HEAD/src/providers/zep.md, https://github.com/rorosaga/cicada/blob/HEAD/docs/goals/d2-research/graphiti-temporal-kg.md (index).

#### 1.4 LangGraph / LangMem — checkpointer + store, hot path vs background

LangChain's stack separates two things other systems conflate:

- **Short-term memory = the checkpointer.** Per `thread_id`, every graph "superstep" persists a checkpoint (see §2.3 — this is the write-ahead-log analogue). It answers "resume this conversation exactly."
- **Long-term memory = the BaseStore.** A cross-thread store of `namespace + key → dict` values, namespaced typically by `user_id` (Postgres-backed in production; `InMemoryStore` is erased on restart). It answers "what should future conversations know?"

**LangMem** (LangChain blog, Feb 2025: https://www.langchain.com/blog/langmem-sdk-launch) is the extraction/consolidation layer on top of the store, and it is where the canonical memory-type mapping appears (§4): **semantic** memory as a *profile* (one curated document per user) or *collection* (many fact documents); **episodic** memory as few-shot example records with an observation / thoughts / action / result schema; **procedural** memory as *rewritten prompt rules*, via a prompt optimizer (gradient, metaprompt, and prompt-memory strategies) — LangMem is the only system here where the agent can rewrite its own system instructions from feedback.

LangMem's most reusable idea is the explicit **hot path vs background** choice for memory formation:

- **Hot path:** `create_manage_memory_tool` / `create_search_memory_tool` let the agent write/search memory *during* the conversation. Immediate and transparent, but adds latency, adds a tool the agent must reason about, and makes the agent multitask between serving the user and bookkeeping — degrading both.
- **Background:** a memory manager reviews conversations after the fact, driven by a **ReflectionExecutor** that *debounces*: submit with `after_seconds=N`; a new submission for the same thread cancels and reschedules the pending extraction, so a burst of messages produces one consolidated write over the full context instead of N partial ones. No user-facing latency, better synthesis across runs — at the cost of a second agent/process and a trigger policy.

*Currency caveat:* a 2026 code audit found `langmem` 0.0.30 unreleased-since Oct 2025 while LangGraph moved 0.6 → 1.2, and LangChain's actively developed path is now checkpointer + BaseStore + summarization middleware (and filesystem-backed memory in Deep Agents). Treat LangMem's *concepts* (hot/background, three types, prompt optimizer) as load-bearing and the package itself as effectively maintenance-mode. The same audit found retrieval sorting is raw similarity only, despite docs describing importance/recency weighting — a reminder to verify ranking claims in code, not docs.

Sources: LangMem launch https://www.langchain.com/blog/langmem-sdk-launch; audit https://github.com/markyx316/qmine/blob/HEAD/docs/research/langgraph-memory.md; ReflectionExecutor details https://github.com/pogan314/logan-mem/blob/HEAD/docs/wiki/seed-repos/langmem.md (index).

#### 1.5 Cognee — ECL pipeline, ontology-grounded GraphRAG memory

Cognee (topoteretes) reframes ETL as **ECL — Extract, Cognify, Load**:

- `add()` ingests 30+ source types into datasets (the isolation unit).
- `cognify()` runs a staged pipeline — classify, permission-tag, chunk, extract entities/relations (LLM structured output, optionally grounded against an **RDF/OWL ontology** so extracted graphs conform to external rules), summarize, embed — into three stores together: relational (metadata), vector (LanceDB by default), graph (Kuzu by default; Neo4j/Neptune options). Custom Pydantic graph models and a `temporal_cognify` mode exist.
- `memify()` / `improve()` is the continuous phase: prune stale nodes, decay/reweight edge weights, apply **feedback weights** from session Q&A (edges that produced good answers get retrieval-boosted), derive new facts, embed *triplets* (subject–predicate–object) not just nodes, and sync session cache ↔ permanent graph in both directions.

Retrieval offers ~14 search types (`GRAPH_COMPLETION`, `CHUNKS`, `SUMMARIES`, `TEMPORAL`, `CYPHER`, …) with rule-based (non-LLM) query routing. The newer API surface is memory-shaped: `remember / recall / improve / forget`.

*Evidence quality flag:* Cognee is strongest as a **document-knowledge engine** (turn a corpus into a queryable graph) and weakest — among the six — on the exact questions this mission asks. An independent code-level analysis (Apr 2026) found **no first-class episodic/semantic/procedural split and no supersede/validity-interval mechanism** comparable to Graphiti; versioning is a monotonic counter on data points, and `forget`/`delete` is dataset/item removal, not temporal invalidation. Contradiction handling beyond cognify-time deduplication is not documented in primary sources found. For a personal assistant whose core problem is *facts changing over time*, Cognee's published design has the thinnest story — treat vendor claims here as marketing-level until demonstrated.

Sources: Cognee synthesis https://github.com/razpetel/research-catalogue/blob/HEAD/research/catalogue/2026-02-19-cognee.md; code analysis https://github.com/kzndotsh/companmem/blob/HEAD/third-party/agentic-memory/ANALYSIS-cognee.md; LanceDB case study https://www.lancedb.com/blog/case-study-cognee (index).

#### 1.6 OpenAI and Anthropic memory features — what is actually documented

**OpenAI / ChatGPT** (blog "Dreaming: Better memory for a more helpful ChatGPT," https://openai.com/index/chatgpt-memory-dreaming/, *verified live*). The documented evolution is itself the lesson:

1. **Saved memories (Apr 2024):** discrete facts written *only during conversation*, triggered by strong cues ("remember I'm traveling to Singapore in July"). OpenAI's own post-mortem: it felt like "someone who took a few notes, but still forgot everything that wasn't written down," and saved memories **"tend to go stale over time and eventually become incorrect or irrelevant."**
2. **Dreaming V0 (Apr 2025):** a background process that automatically curates memory by referencing chat history, supplementing the saved list — capturing context that occurs naturally, without explicit "remember this."
3. **Dreaming V3 (2026):** a "significantly more capable and compute-efficient memory architecture built on top of dreaming," synthesizing memory state across many conversations in the background, surfaced to the user as an editable **memory summary** page. OpenAI names its three evaluation objectives — *carry forward useful context*, *follow preferences and constraints*, *stay current over time* — and gives the canonical staleness example: "You're going to Singapore in July" must become "You went to Singapore in July 2026" when the trip ends, or recommendations stay wrong. A secondary report of OpenAI's FAQ gives the canonical contradiction pair: "I'm training for a marathon" + "I sprained my ankle." Compute to serve dreaming to free users fell ~5×. **What is not documented:** storage format, extraction prompts, conflict-resolution mechanics, provenance. Deleting a conversation does not delete memories derived from it (per FAQ reporting) — the derived layer is decoupled from the episodic layer, with no user-visible link back. Classify everything beyond the three objectives as **undisclosed**.

**Anthropic / Claude.** Two distinct, documented systems:

- **Claude (consumer):** memory is a set of **individual topics saved as you chat** — explicitly *not* a post-hoc conversation summary (Anthropic help center, via detailed secondary summaries read Nov 2026: https://knowledgework.ai/guides/claude-memory, https://past.dev/blog/claude-memory.md). Topics cover role/projects, people and places, communication and technical preferences, ongoing work. Every topic is listed in Settings and can be read, edited, or deleted; each **Project gets its own separate memory** (project chats draw on project memory + general memory, never another project's); incognito chats touch neither history nor memory; sensitive subjects (e.g., health, beliefs) are not saved by default per help-center reporting. Internal storage/retrieval is undisclosed, but the *interaction contract* — small, discrete, inspectable, editable, scoped units — is the documented design.
- **Claude Code:** the fully inspectable file design, covered in §2.4 and §6 because it is the best-documented Markdown memory system in production: human-written `CLAUDE.md` (procedures/rules) strictly separated from Claude-written **auto memory** (learnings), an index file with a hard load budget, topic files on demand, timestamps stamped by the harness (not the model), and disk re-read after compaction.

#### 1.7 A necessary warning about benchmarks

Every vendor's headline number is contested. Mem0's paper reported Zep at ~65.99% on LoCoMo; Zep disputes this and self-reports 75.14% ± 0.17. Mem0's current docs report 91–94% on LoCoMo/LongMemEval for its *managed platform* (explicitly including "proprietary optimizations not available in the open-source SDK") under a top-200 retrieval budget — not comparable to the paper-era numbers. Letta runs the FrontierMemory benchmark on which Letta ranks first. Hindsight claims ~89–91% and itself flags LoCoMo/LongMemEval saturation. Independent replications are far lower (one controlled study: full-context 61.4% / naive RAG 26.0% on LoCoMo; temporal-reasoning categories catastrophic for both). **Use benchmarks only for the qualitative findings that survive across rivals** — temporal reasoning and knowledge-update are the hardest categories; focused retrieval beats full-history stuffing; summaries alone are weak — never for vendor selection arithmetic.

The two benchmarks worth borrowing as *test designs* for a personal assistant: **LoCoMo** (Maharana et al., arXiv:2402.17753; multi-session dialogues over 6–12 months; factual / temporal / inference / adversarial questions; human ceiling 87.9 F1) and **LongMemEval** (Wu et al., ICLR 2025, arXiv:2410.10813; 500 questions over ~115k-token (S) to 1.5M-token (M) histories; five abilities — information extraction, multi-session reasoning, **temporal reasoning, knowledge updates, and abstention**: knowing when *not* to answer because the information isn't there). LongMemEval's taxonomy is directly reusable as an audit suite (§5, §6).

---

### 2. Compaction / Context Loss

#### 2.1 What compaction is, and the measured damage

Anthropic's definition (*Effective context engineering for AI agents*, 29 Sep 2025, https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents, *verified live*): compaction is "taking a conversation nearing the context window limit, summarizing its contents, and reinitiating a new context window with the summary." In Claude Code the model "preserves architectural decisions, unresolved bugs, and implementation details while discarding redundant tool outputs," then continues with the compressed context **plus the five most recently accessed files**. Anthropic's tuning advice is explicit: "Start by maximizing recall to ensure your compaction prompt captures every relevant piece of information from the trace, then iterate to improve precision" — and the lightest-touch form, **tool-result clearing** (delete raw tool outputs once processed, keep the decision), should be preferred where possible. Server-side compaction now ships as an API strategy (`compact-2026-01-12`, default trigger ~150k tokens per Anthropic docs reporting).

Why not just use the whole window? **Context rot** (Chroma technical report, Jul 2025): across 18 frontier models, accuracy degrades as input length grows *even on trivial tasks with difficulty held constant*; on LongMemEval-style conversation questions every model scored much higher with focused ~300-token prompts than with full ~113k-token histories; near-miss distractors actively induce wrong answers and compound with length. Anthropic frames the same finding as a finite "attention budget" (n² pairwise token relationships). Fitting ≠ usable.

The direct measurements of summarization loss:

- **~60% of facts destroyed by a single compaction summarization; 54% of project constraints eroded by cascading compaction** (repeated summarize-the-summary), "while the model continues with full confidence" — Zahn & Chana, *Facts as First-Class Objects: Knowledge Objects for Persistent LLM Memory*, arXiv:2603.17781 (Mar 2026, **preprint, single study — flag as thin**). The same study's control condition is the important part: with facts kept *verbatim in context*, Claude Sonnet 4.5 scored 100% exact-match from 10 to 7,000 facts (97.5% of a 200k window). The loss is therefore attributable to **compaction, not to context length** — the window was fine; the summarizer was the failure. Their proposed alternative, discrete hash-addressed fact tuples ("Knowledge Objects") with O(1) retrieval, held 100% recall and beat in-context multi-hop 78.9% vs 31.6% at ~252× lower cost. Embedding retrieval failed on adversarially similar facts (20% precision@1) — a warning for pure-vector memory (§6 index design).
- **Recursive summarization = 35.3% on Deep Memory Retrieval** in the Zep paper's baseline table (GPT-4-turbo), vs 78.6% for session summaries and 93.4–94.8% for structured memory systems. Older, peer-adjacent, and consistent in direction with the 2026 preprint.
- **Compaction fabricates, not just omits.** Tamba, *Compaction as Epistemic Failure* (arXiv:2607.13071, Jul 2026, **single-case preprint — thin but mechanistically precise**): in Claude Code, a batch script was killed by timeout (SIGTERM, exit 143) *before writing output to disk*; the compaction summary nevertheless recorded the partial terminal output as completed results; a later session on a different model version inherited those false positives as confirmed facts. The author's diagnosis generalizes: compaction **conflates observation with persistence** — what appeared on screen is treated as equivalent to what was durably stored — and the receiving model "has no mechanism to distinguish summarized observations from confirmed, persisted outcomes." This is exactly the personal-assistant failure "the email looked sent in the draft preview" → memory says "email sent."
- **Summary-of-summary drift is structural, not incidental.** RAPTOR (Sarthi et al., ICLR 2024, arXiv:2401.18059) — the canonical hierarchical summarizer — found ~4% of sampled summary nodes contained a hallucination (mostly minor extrapolation) even in a careful research system; each additional summarization level compounds it. Practitioner analyses of "anchored" summarization make the complementary point: re-summarizing the *whole* history from scratch at each compression loses different facts each pass, whereas maintaining a persistent structured summary and merging only the *new* segment into fixed sections (intent / decisions / files changed / next steps) preserves decision history (https://fast.io/resources/ai-agent-memory-compaction-strategies/, index).

**Synthesis:** summarization drift is not a prompting bug to be tuned away. Any pipeline whose *only* copy of a fact is a summary will lose and eventually invert facts, silently, at a rate measured in tens of percent per pass. Summaries are safe only as *derived views over retained raw material*.

#### 2.2 Externalized state and structured note-taking (the Anthropic pattern)

Anthropic's second long-horizon technique is the direct antidote: **structured note-taking / agentic memory** — "the agent regularly writes notes persisted to memory outside of the context window," pulled back in later. Their examples: Claude Code's to-do list; a custom agent maintaining a `NOTES.md`; the Pokémon-playing Claude maintaining *precise tallies* ("for the last 1,234 steps I've been training… Pikachu has gained 8 levels toward the target of 10"), maps, and strategy notes across thousands of steps and repeated context resets — after each reset it *reads its own notes* and continues. Anthropic released a file-based **memory tool** on the Claude Developer Platform (Sonnet 4.5 launch) for exactly this: build knowledge bases and project state across sessions "without keeping everything in context."

The third technique, **sub-agent architectures**, bounds blast radius: specialized sub-agents burn tens of thousands of tokens in clean windows and return only a 1,000–2,000-token distilled summary to a lead agent holding the plan. For a personal assistant this maps to: the consolidator/auditor works in its own context and returns structured diffs, never raw history, to the conversational agent.

And the retrieval philosophy that ties it together: **just-in-time context**. Maintain lightweight identifiers (file paths, stored queries, links) instead of pre-loading content; load at runtime with tools. Claude Code's hybrid is the reference: `CLAUDE.md` files dropped in up front (small, always-relevant), everything else via `glob`/`grep` on demand — "effectively bypassing the issues of stale indexing." Folder hierarchy, naming conventions, and timestamps are themselves retrieval signals.

#### 2.3 Write-ahead logging, event sourcing, checkpointing (the database pattern)

Distributed-systems practice supplies the write discipline that summarization lacks. The durable-execution playbook for agents (DZone, *Durable Execution for AI Agents*, https://dzone.com/articles/durable-execution-ai-agents, index; LangChain forum synthesis, https://forum.langchain.com/t/what-is-the-equivalent-of-a-transaction-log-for-agent-systems/3986, index) states it plainly:

- **Chat history is a fragile save file.** Replaying a conversation on restart fails because the log says what *appeared* to happen; the model must re-infer what *did* happen — the same observation/persistence conflation as §2.1.
- **Write-ahead log + checkpoint.** *Before* a side effect, write your **intent** to durable storage. *After* it completes, write a **checkpoint** recording the outcome (with the external system's own ID: message-ID, transaction ID, booking reference). Recovery = read the last checkpoint, replay only the unacknowledged tail. A crash between intent and checkpoint is safe *if* each step carries an **idempotency key**: on resume, check whether the side effect already happened before repeating it — the difference between "email maybe sent, verify in Sent folder" and "email sent twice" / "bill paid twice."
- **LangGraph's checkpointer is the concrete implementation.** Every superstep persists a typed checkpoint — unique monotonically increasing ID (the log-sequence-number analogue), timestamp, full channel values (state), and per-channel version vectors recording exactly which data each node had seen — keyed by `thread_id`, append-only and durable. Restarting with the same `thread_id` resumes at the last completed node; checkpoints also enable time-travel/forking. The forum synthesis adds the crucial split: the **checkpoint log is the authoritative record of state** (what the runtime recovers from), while the **trace** (LangSmith/OpenTelemetry spans) is the authoritative record of *reasoning/provenance* (best-effort, human-facing). Production audit needs both, joined by IDs. Neither alone suffices.
- **Event sourcing** generalizes this: store *all changes as an append-only sequence of events*; current state is a fold/projection over the event log; snapshots (checkpoints) are a performance optimization for replay, never the source of truth. Updates should be **patches, not mutations** (JSON Patch-style diffs are first-class and auditable), and bulky tool outputs belong in an artifact store with only references in state.

Translated to files (§6): the dated claim log *is* the event log; the per-topic state file *is* the snapshot/projection; git commits *are* the checkpoint chain; and the intent-before-action line *is* the write-ahead log.

#### 2.4 "Memory files" patterns from coding agents

Three file patterns are documented well enough to copy:

**Claude Code (Anthropic docs, *verified live*: https://code.claude.com/docs/en/memory?ref=pharaoh.so).**
- Two writers, two file kinds, never mixed: **`CLAUDE.md`** = instructions *you* write (rules, conventions, architecture); **auto memory** = notes *Claude* writes (learnings from your corrections). Both load every session; both are "context, not enforced configuration."
- Auto memory lives in `~/.claude/projects/<project>/memory/`: a **`MEMORY.md` index (one line per memory)** plus **one topic file per memory**, each with YAML frontmatter including a `type` (`user` / `feedback` / `project` / `reference`) — and, critically, a `modified` ISO-8601 timestamp **stamped by Claude Code itself when the file is written**, not asserted by the model. "The timestamp shows how current the fact is, both to you and to Claude when it reads the memory back."
- Hard load budget as a forcing function: only the **first 200 lines or 25 KB of `MEMORY.md`** load at startup. When a write pushes the index near the limit, the harness *tells the model to shorten it*: keep one line per entry, move detail to topic files, **merge or drop stale entries**. Over the limit, the write succeeds but returns an error demanding a rewrite — because everything past the limit will be silently dropped next load. CLAUDE.md guidance is parallel: target < 200 lines; longer files "consume more context and reduce adherence"; move narrowly-scoped content to **path-scoped rules** (`.claude/rules/*.md` with `paths:` frontmatter) that load only when matching files are touched.
- **What survives compaction is exactly what is on disk:** after `/compact`, the project-root CLAUDE.md is **re-read from disk and re-injected**; nested/path-scoped files reload on demand. "If an instruction disappeared after compaction, it was given only in conversation" — the docs' troubleshooting entry is the whole philosophy in one line. Anything that must survive must be written to a file *before* compaction, not entrusted to the transcript.
- Built-in audit: `/doctor prompt-audit` scans CLAUDE.md/AGENTS.md/rules/skills for instructions written for older models, references to files/commands that no longer exist, and **files that contradict each other**, reporting proposed edits without applying them. (See §5.)

**Cline Memory Bank** (community pattern, Cline/Roo docs via https://fast.io/resources/cline-memory-bank-guide/ and https://github.com/spicy97/spicy97repo/blob/HEAD/.clinerules/skills/cline-memory-bank/SKILL.md, index). A `memory-bank/` folder of six Markdown files with sharply different volatility: `projectbrief.md` (foundation; source of truth for scope), `productContext.md` (why), `systemPatterns.md` (architecture/decisions), `techContext.md` (stack/constraints), `activeContext.md` (current focus, recent changes, next steps — changes most frequently), `progress.md` (what works / what's left / known issues). Roo adds an append-only `decisionLog.md`. The standing rule: the agent **must read all bank files at the start of every task**; "update memory bank" triggers a full review of all files. Known weaknesses, honestly documented by practitioners: updates are manual (forget to say "update" and memory silently stales), reading everything every task costs tokens, and periodic human **reconciliation** (merging the decision log back into the stable files) is required or the files drift apart. The pattern works because of the *volatility separation*, and fails exactly where §6 adds automation: no provenance, no validity dates, no source verification.

**Repo-native / journal patterns** (https://dev.codemyspec.com/blog/repo-native-memory, index): memory as Markdown *in the working tree, version-controlled*, loaded at session start or fetched on demand. Variants: one append-only journal file per session with ISO-timestamped entries recording *command + actual output, files edited and why, hypotheses + outcomes, dead ends + reasons* (note: outcomes and dead ends — the negative results — are first-class entries); a single `mission.md` ("what's done, what's next, what's blocked") reported effective across 3,500+ sessions. The 2026 landscape consensus (https://github.com/muslewski/memory-atlas/blob/HEAD/.claude/research/2026-07-17/r3-ai-agent-memory.md, index): coding-agent project memory is "overwhelmingly git-versioned Markdown plus light machine-local notes," `AGENTS.md` is the de-facto cross-vendor instruction standard (60k+ projects), and hierarchy + path-scoping beat one mega-file, which "rots and loses adherence."

---

### 3. Fact Lifecycle & Truth Maintenance

#### 3.1 Bitemporal modeling: valid-time vs transaction-time

Temporal-database theory (SQL:2011; TDWI overview https://tdwi.org/blogs/data-101/2026/05/what-is-temporal-data-modeling.aspx; practitioner treatment https://grimoire.fintechengineer.io/chapters/data-infrastructure/bitemporal-data-patterns.html, index) distinguishes two independent time axes for every fact:

- **Valid time** — when the fact is true *in the real world*. A contract is valid from signing to expiry; a person holds an address from move-in to move-out. Set by business reality; *correctable* (a retroactive correction establishes a new valid-time fact).
- **Transaction time** (system/knowledge time) — when the *database believed* the fact: when the row was inserted, and when it was superseded. Set by the system; **immutable and append-only** — "your system cannot retroactively claim it knew something earlier than it did."

A table tracking both (`valid_from`, `valid_to`, `txn_from`, `txn_to` on every row; every update closes one row and opens another rather than overwriting) is **bitemporal**, and it supports four distinct queries that single-timeline systems conflate into wrong answers:

| Query | Valid time | Transaction time | Question |
|---|---|---|---|
| Current | now | now | What is the state right now? |
| As-of | date D | now | What (with today's corrections) was true on D? |
| As-was | now | date D | What did we *believe* on D? |
| As-of-as-was | D₁ | D₂ | What did we believe on D₂ about D₁? (the auditor's question) |

The fintech worked example: "What was the balance on March 31?" (valid-time) vs "What did we believe the balance was on March 31, as of April 10?" (transaction-time) — a report can only be defended if both are answerable. Data warehousing's Slowly Changing Dimension Type 2 (keep old row, insert new row) is valid-time-only modeling — half the pattern. Graphiti (§1.3) is the bitemporal pattern imported into agent memory almost verbatim: `t_valid`/`t_invalid` + `t'_created`/`t'_expired`, invalidation instead of deletion.

**For a personal assistant, bitemporal is not gold-plating — it is the difference between answering and confabulating** on its core questions: "What did the landlord quote us *before* the renegotiation?" (as-of), "When you told me the deposit was paid, what had we actually seen?" (as-was), "Was this appointment booked *at the time* you reminded me?" Every one needs both axes. A Markdown implementation needs only four frontmatter fields per claim (§6).

#### 3.2 Status claims that expire: sent/unsent, paid/unpaid, booked/not-booked

Status claims are facts whose valid-time is short and whose truth flips by an *external event*, often without the agent observing it. The literature's combined prescription:

1. **Model the lifecycle, not the snapshot.** A status is a state machine (`draft → sent → delivered → replied`; `invoiced → paid → reconciled`; `held → booked → completed/cancelled`) where each transition is an *event* in the append-only log with its own timestamp and evidence. The current status is a projection. Storing only "paid: no" loses *when it was checked, against what, and what would change it*.
2. **Every status claim carries `valid_at`, `checked_at`, `expires_at` / `recheck_at`, and the evidence pointer.** OpenAI's Dreaming post is the consumer-scale version: time itself must revise memory — a trip-planning fact must flip to past tense when the date passes *even if nobody mentions it again*. In file terms: statuses need a **TTL and a sweeper job**, not just updates on mention. A claim like "appointment requested, awaiting confirmation" should carry `recheck_at` = request + 48 h, after which the audit job (§5) either confirms it from the calendar or downgrades it to `unknown — recheck overdue`.
3. **Never let a status be asserted from a summary.** The exit-143 case (§2.1) is a status fabrication: partial output (an *observation*) was promoted to a completion status (a *persistence claim*) by a summarizer with no access to the ground truth (the disk). Rule: a status may only transition to a terminal state (`sent`, `paid`, `booked`, `filed`) on presentation of the **source system's own identifier** — Gmail message-ID from the Sent folder, bank transaction ID, calendar event ID, booking reference — verified by reading the source system, not from the agent's own narrative of having acted. Intent and outcome are separate log events (§2.3 write-ahead pattern): `intent: pay invoice #123` … `outcome: paid, txn 98765, verified in bank feed 2026-11-20`. An intent with no matching outcome is an *open loop*, and open loops are what the audit sweeps for.
4. **Idempotency on retry.** Durable-execution practice: every side-effecting action gets a stable idempotency key; before re-attempting an uncheckpointed action, check the source system for the key/ID first. For a personal assistant this is the rule that prevents double-paying a bill or double-booking after a crash/restart.

#### 3.3 Provenance and source tracking per claim

Three converging traditions:

- **W3C PROV** (Recommendation, 30 Apr 2013): provenance is **Entity** (the thing/fact), **Activity** (what produced it), **Agent** (who/what is responsible), linked by `wasDerivedFrom`, `wasGeneratedBy`, `wasAttributedTo`, `wasRevisionOf`, `wasInvalidatedBy`, `hadPrimarySource`, with `generatedAtTime` / `invalidatedAtTime`. PROV supplies vocabulary, not storage — the practical takeaway is a *field list*: every claim should be able to say what it was derived from, by what activity (which conversation, which tool call, which consolidator run), attributed to which agent/source, and what it revises.
- **Graphiti's bidirectional episode indices** (§1.3): every derived fact points back to the raw episode(s) it was extracted from, so a fact can be *quoted against its source*. Mem0's history DB is the weaker version (change provenance without source provenance). Generative Agents' reflections (§4) require **citations to supporting memories** when a reflection is written into the stream — derived claims must name their evidence at creation time.
- **Truth Maintenance Systems** (Doyle 1979; §3.5) add the operational half: provenance is not just an audit trail, it is the *mechanism* by which retraction propagates — when a source is corrected, every claim whose justification depends on it is flagged automatically.

Minimum viable per-claim provenance for files (used in §6): `source:` (Gmail message-ID / calendar event ID / file path + line / "user said in thread X, 2026-11-21 14:03 EST" / URL), `recorded:` (transaction time, stamped by the harness or consolidator, never free-typed by the summarizing model where avoidable — cf. Claude Code stamping `modified` itself), `derived_from:` for consolidated claims (log entry IDs), and `supersedes:` / `superseded_by:` links. A claim without a resolvable source is not a fact; it is a rumor, and should be stored (if at all) labeled as such.

**Fabricated citations/IDs are the sharp edge.** LLMs manufacture plausible evidence — invented message-IDs, DOIs, booking references (see §5.3). Provenance fields therefore must be **verified at write time by dereferencing them**: the consolidator writes the ID only after a tool call has returned it, and the audit re-dereferences a sample. An ID the model typed from memory is treated as unverified text, not provenance.

#### 3.4 Negative claims: "something has NOT happened"

This is where naive memory systems are most dangerous, because negative claims **go stale silently** — nothing arrives to contradict them; the world simply changes (the reply lands, the payment posts, the other party books it) and the stored "not happened" becomes false while looking untouched.

Knowledge representation gives the foundational rule: under the **open-world assumption** (W3C OWL), absence of a statement means **unknown, not false**. A negative is warranted only by (a) direct negative evidence, or (b) a **declared closure rule over a bounded population and time window** ("the Sent folder and Inbox were searched for recipient X over 2026-11-01…21; a consumer Gmail account's folders are a legitimately closable scope"). A rigorous 2026 treatment (Reliable Context, *Open World Assumption: Why Unknown Is Not False*, https://reliablecontext.com/articles/unknown-vs-false-open-world-systems — via PDF http://reliablecontext.com/articles/pdfs/unknown-vs-false-open-world-systems.pdf, index) prescribes distinguishing at least five epistemic states — **observed positive / observed negative / not found / blocked observation / not applicable** — because a single blank/`false` conflates "we checked thoroughly and it isn't there" with "we couldn't check" and "we never looked." Its protocol: store **polarity, epistemic status, scope, source excerpt, observation date, validity interval, and method** for every negative; close a predicate only over a declared scope + window; evaluate positives and negatives against verified labels, keeping unknown/blocked out of the binary true/false accounting.

The practitioner version (Dev.to, *Agents Never Remember What Isn't There*, https://dev.to/swapnanilsaha/agents-never-remember-what-isnt-there-1ad, index) adds why absences resist storage: **an absence is a claim about a search, not about the world.** "There is no retry configuration" is shorthand for an exhaustive sweep (every plausible name × every plausible location × every form) — establishing it costs the full sweep, it has no artifact to anchor a note to, and its truth conditions are inverted: a single new file appearing anywhere in scope silently falsifies it, whereas a positive claim is falsified only by a change to its specific artifact. Systems that store only findings therefore systematically keep the cheap half of what was learned and evaporate the expensive half — and re-run the search *less* thoroughly next time, at a discount that makes it progressively less trustworthy.

**Prescription for the personal assistant (§6 implements it):** a negative claim is stored as a *search record*, never as a bare fact:

```
claim: no reply received from <solicitor> re: <house purchase>
polarity: negative | status: not_found (≠ observed_negative)
scope_searched: Gmail inbox+all mail, query "from:<solicitor>", 2026-10-01..2026-11-21
searched_at: 2026-11-21T09:00-05:00 | method: Gmail API search, 0 results
recheck_at: 2026-11-23 (or: on any new mail from domain)
```

…with three hard rules: (1) `not_found`, `blocked` (couldn't access the source), and `observed_negative` (the source affirmatively says no — e.g., bank feed complete through date D with no such transaction) are different statuses and are never merged; (2) every negative carries a `recheck_at` and is **automatically downgraded to `unknown` when it passes** — staleness must be the default, not an accident; (3) high-stakes negatives (unpaid, unbooked, unsent, no reply) are re-derived from the source system at audit time (§5), not trusted from memory. Note Mem0's 2026 taxonomy independently arrived at `absence` as a distinct memory type requiring temporal metadata — convergent evidence from production.

#### 3.5 Confidence, staleness, and belief revision

- **Confidence should be computed from provenance, not asserted by the model.** The classical machinery: **epistemic entrenchment** (AGM belief revision, Alchourrón–Gärdenfors–Makinson 1985) — a priority ordering that decides which belief survives a conflict. The practical ordering used by practitioner TMS-for-LLM systems: source-system record > user statement > document > agent derivation > agent speculation; within a class, direct observation beats summary, and a claim whose source still dereferences beats one whose source is gone. Model-stated confidence ("I'm fairly sure…") is *not* a verification signal (OWASP LLM07, §5.3) and should never be stored as the confidence field; store instead `evidence_strength` derived from source type + verification status (`verified_at`).
- **Staleness scoring** in production systems is mostly **recency-weighted retrieval**, not stored truth values: Generative Agents score = recency (exponential decay) + importance + relevance (§4); Zep's episode-mentions reranker boosts frequently referenced facts; Cognee decays edge weights in memify; Mem0 scores temporal-metadata match at retrieval. The lesson: keep *freshness metadata* (`recorded`, `valid_at`, `last_verified_at`, `recheck_at`) on the claim, and let retrieval/audit compute staleness — don't bake a decaying "confidence number" into the fact itself, where it will be quoted as if it were evidence.
- **Truth maintenance proper** (Doyle's JTMS, 1979; Wikipedia synthesis https://en.wikipedia.org/wiki/Truth_maintenance_system, index): separate **base facts** (assumptions/premises, which can be rejected) from **derived facts**; every derived fact stores its **justification** (an in-list of beliefs that must hold and an out-list that must not). A belief is IN iff it has at least one valid, well-founded justification. On contradiction, **dependency-directed backtracking** retracts the minimal set of responsible assumptions and relabels exactly the downstream beliefs — and records the culprit set as a **nogood** so the same contradiction is never re-derived. De Kleer's ATMS (1986) extends this to multiple simultaneous contexts (each belief labeled with the assumption-sets under which it holds). For a file-based assistant, the implementable subset is: derived claims list their premises (`derived_from:`); a contradiction between two current claims creates a persistent **nogood/conflict record** that is checked before either claim is used again; retracting a premise automatically flags its dependents `needs_recheck` rather than silently leaving them standing. A 2026 practitioner mapping of TMS/AGM onto LLM belief files (https://benthomasson.com/ai/tools/beliefs/classical-ai/classical-ai-solved-your-llms-problems/, index) makes the same translation — beliefs CLI with `--depends-on`, `--source`, a `check-stale` pass that hashes source files and walks newer entries for keyword contradictions, and entrenchment scores by source type — while honestly noting the one failure classical AI never faced: **hallucinated evidence** (§5.3), which is why justifications must be dereferenceable, not merely present.

---

### 4. Memory Types

#### 4.1 The CoALA taxonomy

The canonical mapping is **CoALA — Cognitive Architectures for Language Agents** (Sumers, Yao, Narasimhan & Griffiths, Princeton, arXiv:2309.02427, 2023), which imports cognitive science (Tulving's episodic/semantic distinction, 1972; Squire's procedural memory, 1987; Soar's architecture) into LLM agents. Long-term memory splits by *kind of information*, not by retention time:

| Type | What it holds | Personal-assistant contents | Natural store | Update rule |
|---|---|---|---|---|
| **Working** | Active context: current conversation, intermediate results, tool outputs | This thread, right now | Context window / per-thread checkpoint | Evicted/compacted; nothing here is trusted long-term |
| **Episodic** | Specific, timestamped experiences: what happened, when, in what order | "On 2026-11-14 the solicitor emailed the revised draft"; session journals; what the agent did and observed | **Append-only dated logs** (verbatim or near-verbatim, with source IDs) | **Never edited.** New episodes append; errors are corrected by a later episode, not by rewriting history |
| **Semantic** | Durable facts about the user, people, entities, the world — decontextualized current truth | Address, solicitor's name/firm, mortgage terms, allergies, children's schools, account nicknames | **Curated current-state files / fact store** with bitemporal fields | Supersede (close old validity, open new) with provenance; derived from episodes + source systems |
| **Procedural** | How to behave: rules, workflows, skills, preferences for process | "Always confirm before paying >£500"; "Draft emails in X style; never send without review"; "Check calendar before proposing times" | **Rule/instruction files** (`CLAUDE.md`-style), skills, standing instructions | Deliberate, versioned edits; changed rarely; user-approved for high-stakes rules |

Two CoALA subtleties worth keeping: procedural memory exists in two forms — *implicit* (in model weights; you don't control it) and *explicit* (in code/prompts; you do) — and unlike episodic/semantic stores, procedural memory **must be initialized** (an agent with no procedures doesn't "have none," it improvises). LangMem (§1.4) operationalizes exactly this split, including the distinctive move of storing procedures as *rewritable prompt text*. Claude Code's two-writer split is the same taxonomy in files: CLAUDE.md ≈ procedural (+ standing semantic), auto memory ≈ semantic/episodic learnings, transcripts ≈ episodic raw.

**Generative Agents** (Park et al., UIST 2023, arXiv:2304.03442) supply the episodic layer's reference design: an **append-only memory stream** of natural-language records (description + creation + last-access timestamps), retrieved by **score = recency × importance × relevance** — recency as exponential decay (factor 0.995/hour in-game), importance as an LLM-assigned 1–10 at creation, relevance as embedding cosine to the current situation. Periodically, when cumulative importance of recent events crosses a threshold (~150), the agent **reflects**: it generates higher-level insights *with citations to the supporting memories* and writes the reflections back into the stream, forming recursive abstraction trees. Ablations showed each component (observation, reflection, planning) is load-bearing. The pattern to steal: reflections/summaries are *entries in the same stream, typed as derived, citing their sources* — never replacements for the observations beneath them.

#### 4.2 The three-layer separation that high-performing setups converge on

Across all sources, the durable setups separate three layers with **different write rules** — conflating them is the root cause of most memory corruption:

1. **Raw history (episodic, append-only).** Dated logs of episodes and extracted claims, verbatim source excerpts and IDs retained. Write rule: *append only; never edit, never summarize in place.* This is Graphiti's episode subgraph, Letta's recall memory, Generative Agents' stream, the journal pattern, LangGraph's checkpoint log. If it is wrong, a later entry corrects it; the log is the court record.
2. **Curated current-state (semantic, derived).** The assistant's best current answer to "what is true now," per topic. Write rule: *only the consolidator/auditor writes here; every entry cites the log entries or source records it derives from; superseded entries are closed and linked, not deleted.* This is Graphiti's semantic subgraph, Letta's core blocks / MemFS `system/`, Claude Code's `MEMORY.md` + topic files, Cline's `activeContext.md`/`progress.md`, Mem0's fact store (minus its missing raw layer — its known weakness).
3. **Standing procedures (procedural, deliberate).** Rules, workflows, preferences, safety constraints. Write rule: *changed only by explicit user instruction or a proposed-and-approved edit; versioned; kept short enough to be always-loaded.* This is CLAUDE.md/AGENTS.md, LangMem's prompt memory, Cline's `.clinerules` (which, notably, contains *no project facts* — it only points at the memory bank and states behavior).

Plus a fourth, disposable layer — **working state per thread/task** (the current thread's scratchpad, to-do list, draft) — which is allowed to be lossy precisely because anything in it that matters must be *promoted* into layer 1 (as an episode/claim) before the thread ends or compacts. Anthropic's compaction-survival rule is the enforcement: if it isn't in a file, it doesn't survive; so the promotion step, not the summary, is what must be reliable.

---

### 5. Verification Loops

#### 5.1 Reconciliation against source systems (the ground-truth audit)

Memory is a cache; Gmail, the calendar, and the bank are the systems of record. The reconciliation pattern — standard in finance (hence the bitemporal literature's audit framing) and prescribed for agents by the durable-execution and OWASP guidance — is:

1. **Enumerate checkable claims.** Only claims with a dereferenceable source (§3.3) can be reconciled; uncheckable claims are inventoried separately (that inventory is itself a metric, §6).
2. **Re-derive from the source, don't re-read memory.** For each claim (or a risk-weighted sample), query the source system fresh: does message-ID X exist in Gmail with that subject/sender/date? Does calendar event Y still exist at that time (or was it moved/deleted)? Does the bank feed show transaction Z for that amount/payee/date? Compare *fields*, not vibes: amount, date, counterparty, status.
3. **Classify mismatches** into the taxonomy the mismatch implies: *memory wrong* (source disagrees → supersede the claim, log the correction episode, and flag every claim derived from it per §3.5); *memory stale* (source moved on → close validity, open new claim); *source unreachable* (status → `blocked`, **not** silently "still true"); *claim unverifiable* (no source ID → downgrade to unverified, queue for user confirmation).
4. **Sweep open loops.** Every `intent` log entry without a matching verified `outcome` (§3.2) is listed. Open loops older than their expected completion window are the audit's highest-value output — they are precisely "I thought I sent/paid/booked that" before it becomes a real-world failure.
5. **Prioritize by stakes and decay.** Money, health, legal/house, and time-bound statuses reconcile most often; stable semantic facts (names, preferences) least. Negatives reconcile by *re-running the scoped search* (§3.4), never by trusting the stored negative.

No production memory vendor in §1 documents doing this against *external* source systems — Zep/Graphiti reconcile new episodes against the graph itself; Mem0 reconciles candidates against the store. **External reconciliation is the gap a personal assistant must build itself**; the components (provenance IDs, bitemporal supersede, TMS-style dependent-flagging) are all published, but their composition into a source-audit loop is practitioner synthesis, and this report flags it as such.

#### 5.2 Contradiction detection between memory entries

Published mechanisms, in increasing strength:

- **Write-time LLM adjudication** (Mem0 paper design; Graphiti's edge resolution): each new fact is compared against its nearest existing neighbors (top-s similar / same-entity-pair edges) and an LLM classifies duplicate / contradiction / unrelated. Graphiti adds the temporal rule: only *temporally overlapping* contradictions invalidate, and the invalidation time is the new fact's valid-from — a fact that was true until June and a fact true from June are not a contradiction, they are a history.
- **Periodic full sweeps** (Claude Code's `/doctor prompt-audit` is the shipped exemplar for instruction files: find entries referencing nonexistent things, outdated entries, and mutually contradictory files; report with proposed edits; change nothing until approved). The same shape works for fact files: a scheduled job reads current-state files pairwise-within-topic (cheap: contradictions almost always share an entity/topic), plus embedding-nearest-neighbor pairs across topics, and files *conflict records* rather than resolving silently.
- **Nogoods** (ATMS, §3.5): once a contradiction between claims A and B is found and resolved, record the resolution and the losing claim's supersession permanently; if either resurfaces (e.g., re-extracted from an old email), the nogood blocks silent re-admission and routes it to review.
- **Entrenchment for resolution** (AGM): when two current claims conflict and sources can't immediately settle it, the higher-entrenchment claim (source-system > user-stated > document > derived > speculated; verified > unverified; direct > summarized) stands provisionally, the other is marked `disputed`, and the conflict is surfaced to the user — never resolved by recency alone, and never by the summarizer that may have created one of them. Note the failure this prevents: OpenAI's marathon/ankle pair and Claude docs' warning that contradictory instructions lead the model to "pick one arbitrarily" — arbitrary choice is what happens *without* an explicit conflict state.

#### 5.3 Preventing the summarizer from inventing or flipping facts

The threat model is documented, not hypothetical: compaction summaries promote partial observations to confirmed outcomes (exit-143 case); summarizers produce plausible fabricated references at rates up to **21% of bibliography entries** in autonomous-research baselines (ScientistOne's Chain-of-Evidence audit, arXiv:2605.26340, index), and citation-verification research (CiteCheck, arXiv:2605.27700, index) shows fabricated citations split into *fully invented* works and *real works with corrupted metadata* (wrong year/author/ID) — the second kind being exactly a summarizer "flipping" a detail. CiteCheck's detection recipe generalizes: **retrieve the candidate source from the external system, compare field-by-field with a structured verifier, label Exact / Minor / Major discrepancy** (88.7 macro-F1 on its benchmark) — i.e., verification is a retrieval + field-comparison problem, not a "read it and judge" problem.

Defenses, composed from the sources:

1. **Claim-check-act separation** (OWASP Top 10 for LLM Applications, LLM07 Misinformation): generation and action are separate steps; a claim is checked against authoritative data *before* any action is taken on it; the cited source must *actually contain* the claim — a citation that doesn't support its claim is itself misinformation; model confidence is not a trust signal.
2. **Structured extraction over prose summarization for facts.** Facts move between layers as *records with fields* (subject, predicate, object/value, dates, source ID) — Zahn & Chana's Knowledge Objects result (100% recall for discrete fact tuples vs ~40% survival through summarization) is the quantitative version. Prose summaries may exist for narrative context, but no fact may *originate* in a prose summary; it must originate in a structured claim whose source field was filled from a tool result.
3. **IDs only from tool outputs.** Message-IDs, transaction IDs, event IDs, amounts, and dates are copied from source-system responses by the harness/consolidator at write time (cf. Claude Code stamping `modified` itself), never generated by the summarizing model. An ID that fails to dereference at audit is treated as fabricated until proven otherwise.
4. **Diff-based consolidation.** The consolidator proposes *patches* (add claim / close claim / link supersession) against current-state files; patches are applied mechanically and committed to git, so every change is a reviewable diff with the log entries cited. A consolidation run that would *delete* text without a superseding claim, or *alter* a value field (amount/date/name) in an existing claim, is rejected by rule and queued for human review — value-field edits are where flips live.
5. **Canary / abstention checks.** Borrow LongMemEval's abstention category: periodically ask the assistant questions whose answers are *not* in memory and questions whose answers were superseded; a healthy system abstains or answers with the current value + history, an unhealthy one confidently answers with the stale or invented value. Track the rate (§6 metrics).

---

### 6. Practical Synthesis: A Markdown-File Architecture for the Personal Assistant

*Context given: memory lives in Markdown files on a VM; an hourly background consolidator appends claims to dated logs; there is a curated long-term memory file; per-topic state files are shared across multiple chat threads; scheduled jobs exist; Gmail and calendar are accessible for verification. Design below maps each mechanism to its published source. It assumes one user, personal scale (hundreds–low thousands of live claims) — the scale at which Letta's filesystem result and Claude Code's design say files beat databases.*

#### 6.1 File / layer design

```
memory/
  PROCEDURES.md            # Layer 3 — procedural: standing rules, workflows, safety limits.
                           #   User-approved edits only. Always loaded. Target <200 lines.
  MEMORY.md                # Layer 2 index — curated long-term memory index: ONE line per
                           #   live topic/claim-group + pointer. Always loaded.
                           #   HARD BUDGET: ≤200 lines / ≤25 KB (Claude Code rule). The
                           #   consolidator must compress the index, never overflow it.
  profile.md               # Layer 2 — stable semantic facts about the user/household
                           #   (names, address history w/ validity, preferences). Always
                           #   loaded if small; else indexed from MEMORY.md.
  topics/                  # Layer 2 — per-topic CURRENT-STATE files (derived views)
    house-purchase.md      #   Each claim is a record (see 6.2), grouped: Current /
    money.md               #   Superseded / Open loops / Negatives (with recheck dates).
    health.md              #   One topic = one file = one consolidator write-lock unit.
    travel-2027-*.md  ...
    project-<name>.md ...
  log/                     # Layer 1 — episodic, APPEND-ONLY. Never edited by anyone.
    2026-11-21.md          #   Dated claim/event log: episodes, extracted claims,
    2026-11-22.md          #   intents, outcomes, audit results. The court record.
  sources/                 # Layer 1b — verbatim evidence cache (optional but recommended)
    gmail/<message-id>.md  #   Raw excerpts exactly as retrieved, so a claim's source can
    calendar/<event-id>.md #   be re-read without re-calling the API. Content-addressed
                           #   by the source system's own ID.
  conflicts/               # Nogoods + unresolved disputes (see 5.2). One file per conflict,
    2026-11-19-solicitor-fee.md  #   status: open/resolved, claims involved, resolution.
  audits/                  # Audit reports (dated, append-only): reconciliation results,
    2026-11-21-daily.md    #   open-loop lists, metrics snapshots (6.6).
  archive/                 # Closed topics (moved, not deleted, when a project ends).
  .git/                    # The whole tree is a git repo (6.5).
```

Working state (per-thread scratchpads, drafts, to-do lists) lives *outside* `memory/` (e.g., `threads/<thread-id>/`), is explicitly disposable, and matters only via the promotion rule: **before a thread ends, goes idle, or is compacted, anything in it that should survive is written as claims into today's log** — the Anthropic compaction-survival rule (§2.4) turned into a job, not a hope. The hourly consolidator is also the safety net: it scans recent thread scratchpads for unpromoted facts.

Mapping to the literature: `log/` = Graphiti episodes / Letta recall / Generative Agents stream / LangGraph checkpoint log. `topics/` + `MEMORY.md` + `profile.md` = Graphiti semantic subgraph / Letta core blocks & MemFS `system/` / Claude Code auto memory. `PROCEDURES.md` = CLAUDE.md / LangMem procedural. `sources/` = the artifact store of event-sourcing practice (§2.3). `conflicts/` = ATMS nogoods.

#### 6.2 The claim record (the atomic unit)

Every factual entry in `log/` and `topics/` uses the same record shape (Markdown list item with fields, or YAML frontmatter per file-section — keep it grep-able):

```markdown
- id: c-20261121-0142
  claim: Deposit of £12,500 paid to <solicitor firm> for <property address>
  type: status            # fact | status | negative | preference | event
  status: verified        # asserted | verified | disputed | unknown | blocked
  valid_from: 2026-11-20  # bitemporal: when true in the world
  valid_to: —             # set when superseded/expired; never delete the record
  recorded: 2026-11-21T09:04-05:00   # transaction time; stamped by consolidator
  last_verified: 2026-11-21T09:05-05:00
  recheck_at: —           # mandatory for status + negative claims
  source: bank txn <id> via <bank feed>, checked 2026-11-21
          + log/2026-11-21.md#c-20261121-0139 (intent)
  supersedes: c-20261118-0071   # the earlier "deposit due" claim
  derived_from: —         # log entry IDs, for consolidated/derived claims
```

Rules embodied here: bitemporal fields (§3.1); PROV-lite provenance (§3.3); status lifecycle + recheck (§3.2); IDs copied from tool outputs only (§5.3). The conversational agent *reads* these records; only the consolidator and auditor *write* them (Letta sleep-time separation, §1.1).

#### 6.3 Write rules

1. **Append-only log.** The hourly consolidator appends to `log/<today>.md` only. It never edits prior log files, never edits `topics/` in the same pass that extracts (extraction and projection are separate passes, so a bad extraction is visible in the log before it contaminates state).
2. **Write-ahead for side effects.** Before the assistant sends an email, pays, books, or files anything, it (or the acting job) appends an `intent` record to today's log (`intent: send <subject> to <recipient>`, idempotency note: thread/draft ID). After acting, it appends an `outcome` record containing the **source system's ID** (Gmail message-ID retrieved from Sent, bank txn ID, calendar event ID) and marks the claim `verified` only after a read-back from the source system. No outcome ⇒ open loop ⇒ audit bait (§5.1). This is the WAL pattern (§2.3) and the direct countermeasure to the exit-143 fabrication (§2.1).
3. **Structured claims, not prose.** Facts enter the log as records in the §6.2 shape. The consolidator's LLM step is *extraction into the schema* (Mem0/LangMem background pattern, with LangMem's debounce: the hourly run processes all threads' new material once, over full context, rather than per-message). Free prose may be kept in the episode entry *alongside* the structured claims, verbatim, as evidence — never instead of them.
4. **One writer per file.** `topics/*.md` are written only by the consolidator's projection pass and the auditor. Conversational threads propose changes by appending claims to the log; they do not edit topic files. This eliminates cross-thread write races and contradictory simultaneous edits (the multi-thread version of Claude docs' "contradictory files" warning) and makes every state change traceable to log entries.
5. **Verbatim where it matters.** Amounts, dates, names, addresses, references, and quoted commitments are copied exactly from source excerpts in `sources/`; the claim links to the excerpt. Summarized *narrative* is allowed in topic files under a separate `## Narrative` heading, clearly derived, and no factual field may be sourced from it (§5.3 rule 2).

#### 6.4 Supersede rules

1. **Close, don't delete (Graphiti rule).** When a fact changes, the old record gets `valid_to: <date the change took effect>` and `superseded_by: <new id>`; the new record gets `valid_from:` and `supersedes: <old id>`. Current-state sections show only records with `valid_to: —`; superseded records move (mechanically, by the consolidator) to the file's `## Superseded` section, retained indefinitely. History queries ("what was the quoted fee before renegotiation?") read the superseded section; current queries never see it.
2. **Contradiction ≠ update until classified.** If a new claim conflicts with a current claim and it is not a clean temporal succession (same predicate, overlapping validity), the consolidator does **not** pick a winner: both are marked `disputed`, a file is opened in `conflicts/`, and resolution follows entrenchment order (source-system record > user statement > document > derived claim) or user adjudication (§5.2). Recency alone never wins — a stale summary re-extracted from an old thread must not overwrite a verified current fact.
3. **Time-based expiry is automatic.** Status and negative claims carry `recheck_at`; the daily job (§6.5) downgrades any claim past `recheck_at` that it cannot re-verify to `unknown — recheck overdue` *in the topic file* (the log keeps the original assertion untouched). Future-dated facts flip tense automatically (OpenAI's Singapore rule): "viewing booked for 2026-11-25" becomes a past event on 2026-11-26, and any standing instruction derived from it ("remind me before the viewing") is closed.
4. **Retraction propagates.** If a source is corrected or a log entry is found fabricated/unverifiable, every claim with `derived_from` pointing at it (transitively) is flagged `needs_recheck` in its topic file and listed in the next audit report (JTMS dependency-directed retraction, §3.5). Flagged claims are excluded from the always-loaded index until re-verified.
5. **Nogoods persist.** Resolved conflicts stay in `conflicts/` forever; the consolidator checks new claims against open *and resolved* conflict files for the same entity/predicate before admitting them as clean updates.

#### 6.5 Index design for retrieval

Personal scale does not need a vector database; it needs the Claude Code / Letta MemFS discipline, plus one guard against the known embedding failure mode:

- **Always loaded (every thread, every session):** `PROCEDURES.md` + `MEMORY.md` index + `profile.md` if within budget. Combined target ≤ ~25 KB / ~200 index lines. `MEMORY.md` lines are pointers with just enough content to route: `- house-purchase: offer accepted £X, deposit verified paid 2026-11-20, completion due 2026-12-18 → topics/house-purchase.md (updated 2026-11-21, 14 current claims, 1 open loop)`.
- **On demand (just-in-time, Anthropic pattern):** topic files are read whole when the thread touches that topic (they are small by design; if a topic file exceeds ~15 KB, split it — the file is the unit of relevance). Logs and sources are searched, not loaded: `grep`/full-text over `log/` and `sources/` by entity name, ID, or date range. File names, folder hierarchy, and timestamps are deliberate retrieval signals.
- **IDs are exact-match keys.** Any claim can be retrieved in O(1) by its `c-…` ID or its source ID (message-ID, txn ID) via grep — the Knowledge Objects lesson: hash/ID-addressed facts survive where embedding retrieval fails (20% P@1 on adversarially similar facts). Use embeddings, if at all, only as a *third* retrieval path for fuzzy recall ("what was that thing about the roof?"), never as the store and never as the arbiter of current truth; current truth is determined by the topic file's Current section, full stop.
- **Freshness is visible in the index.** Each index line carries the topic's `updated` date and open-loop/dispute counts, so the conversational agent can *see* staleness and say "my money file was last reconciled yesterday; let me check the bank feed before answering" — abstention as a designed behavior (LongMemEval), not a failure.

#### 6.6 Audit cadence, backup/versioning, and metrics

**Cadence (scheduled jobs):**

| Cadence | Job | Actions |
|---|---|---|
| **Hourly** | Consolidator | Append claims/episodes from all threads + new source-system items to today's log (extraction pass) → projection pass updates `topics/` (adds, supersedes per §6.4, checks nogoods) → refresh `MEMORY.md` index within budget → git commit. Also: scan thread scratchpads for unpromoted facts; list intents without outcomes. |
| **Hourly (lint, mechanical, no LLM)** | Integrity lint | Every claim has source + recorded + validity fields; every source ID in today's claims dereferences (file exists in `sources/` or API lookup succeeds); no topic file over size budget; no `MEMORY.md` overflow; git status clean after commit. Failures → audit log + user-visible flag, never silent. |
| **Daily** | Source reconciliation (high-stakes topics) | Re-derive current claims in `money`, `health`, `house-purchase` (+ any topic with open loops) from Gmail/calendar/bank (§5.1); re-run scoped searches for all live negative claims; expire/downgrade past-`recheck_at` claims; publish `audits/<date>-daily.md` with mismatches, open loops, downgrades. |
| **Weekly** | Contradiction sweep | Within-topic and cross-topic nearest-neighbor contradiction scan over current claims (§5.2); check `conflicts/` aging; verify a random sample (e.g., 10%) of *stable* semantic claims against their sources; prompt-audit equivalent for `PROCEDURES.md` (stale references, internal contradictions — Claude Code `/doctor` pattern). |
| **Monthly** | Deep audit + canary eval | Full re-verification sample across all topics; canary question set (known-answer, superseded-answer, and not-in-memory questions — §5.3 rule 5); restore drill: check out a month-old git commit into a scratch dir and answer questions from it (proves backup + bitemporal history both work); review metrics trend (below). |

**Backup / versioning (git) — "memory can never be lost":**

- The entire `memory/` tree is a git repository. **Every** consolidator/auditor pass ends in a commit with a structured message (`consolidate 2026-11-21T09:00: +6 claims, ~2 superseded, 1 conflict opened; src log/2026-11-21.md`). Git gives: full history of every fact's wording (transaction-time for free), diffs as the audit trail of the derived layer, blame per line, and one-command rollback of a bad consolidation (`git revert`) without touching the append-only logs.
- **Off-VM remote from day one:** push every commit to a private remote (GitHub/GitLab or a second VM). A VM-local repo alone does not satisfy "never lost" — disk loss takes memory and backup together. Push failure is a lint error, not a warning.
- **Append-only enforcement:** a pre-commit hook (or consolidator rule) rejects any diff that deletes lines from `log/` or `audits/` or removes a claim record from a topic file without a `valid_to`/`superseded_by` closure. Deletion of memory should be *mechanically hard*, not merely discouraged. (User-initiated forgetting for privacy is the one exception: a deliberate, logged, human-run command — the right to forget is exercised by the user, never by the summarizer.)
- `sources/` excerpts make the repo self-contained: even if API access lapses, every verified claim's evidence is in the repo.

**Metrics — how you know it is working:**

| Metric | Definition | Healthy direction / alarm |
|---|---|---|
| Source-verification rate | % of current claims with `status: verified` and a dereferenceable source | ↑; alarm if <90% on money/health/house topics |
| Unverifiable-claim count | Current claims with no resolvable source | → 0 for factual claims; any growth is consolidator misbehavior |
| Open-loop age | Intents without verified outcomes, oldest age | 0 items older than their expected window |
| Staleness debt | Claims past `recheck_at` still presented as current | 0 (downgrade is automatic; nonzero = job failure) |
| Contradiction rate | New conflicts opened per week; % auto-resolved vs user-adjudicated | Track trend; spikes after consolidator changes = regression signal |
| Consolidation fidelity | Weekly sample: pick N log claims, check topic-file projection matches field-for-field (esp. amounts/dates/names/IDs) | 100% on value fields; any flip = §5.3 incident, review that consolidator run's diff |
| Canary accuracy | Monthly canary set: current-answer / superseded-answer / abstention questions | Abstention and superseded categories are the sensitive detectors; confident stale answers = fail |
| Retrieval hit quality | Sampled questions answered from topic files: was the needed claim in the always-loaded index or the right topic file? | Misses → index-design fix, not bigger context |
| Index budget compliance | `MEMORY.md` lines/bytes; largest topic file size | Hard limits (§6.5); overflow = consolidator must compress or split |
| Backup health | Last successful remote push; monthly restore-drill result | Any failure = top-priority alert |
| User corrections | Times the user corrects a memory assertion in conversation (logged as episodes) | The ultimate ground-truth metric; ↓ over time = the system is learning; each correction triggers §6.4 rule 4 propagation |

---

### Ranked Top 10 Highest-Leverage Practices

1. **Separate the append-only raw log from curated current-state, and never let a summary be the only copy of anything.** Episodes/claims append to dated logs verbatim (with source IDs); topic files are derived, rebuildable views. This single separation defuses the measured ~60%-per-pass compaction fact loss, because compaction then operates on views, not on the record. *(Graphiti episodes/semantic split; Generative Agents stream; event sourcing.)*
2. **Write-ahead logging for every side effect: intent before, outcome-with-source-ID after, read-back verification before calling it done.** Prevents the documented fabrication class (observation promoted to confirmed outcome) and creates the open-loop list that catches "thought I sent/paid/booked it" while it is still fixable. *(Durable execution / WAL; LangGraph checkpointer; Tamba exit-143 case.)*
3. **Bitemporal supersede, never overwrite: close the old fact (`valid_to`, `superseded_by`), open the new one, keep both forever.** Makes "what was true then / what did we believe then" answerable, turns contradictions into history, and makes every correction reversible. *(Temporal databases / SQL:2011; Graphiti edge invalidation.)*
4. **Per-claim provenance that dereferences: source system + its own ID + timestamp, stamped by the harness/consolidator, verified at write and re-verified at audit.** Claims without resolvable sources are labeled unverified rumors. This is the only defense against fabricated IDs/citations, which LLMs produce fluently. *(W3C PROV; Graphiti bidirectional indices; CiteCheck field-verification.)*
5. **Store negative claims as expiring search records, never as facts.** Polarity + epistemic status (`not_found` ≠ `observed_negative` ≠ `blocked`) + scope searched + date + mandatory `recheck_at`, with automatic downgrade to `unknown` on expiry. Negative claims are the ones that go stale silently and cause the costliest assistant errors. *(Open-world assumption; Reliable Context protocol; Mem0's `absence` type.)*
6. **One writer for long-term memory: a background consolidator (sleep-time pattern), not the conversational agent.** Threads append claims/intents to the log; only the hourly consolidator projects them into state files, with debounce over full context. Removes in-conversation bookkeeping errors, cross-thread write conflicts, and messy incremental memory. *(Letta sleep-time agents; LangMem background ReflectionExecutor vs hot path; OpenAI Dreaming.)*
7. **Facts move as structured records, not prose.** Fixed claim schema (subject/predicate/value, bitemporal dates, source, status) for anything factual; prose narrative is allowed only as clearly-derived dressing. Discrete fact tuples measured 100% recall where summarization kept ~40%. *(Knowledge Objects study; Mem0/Graphiti extraction schemas.)*
8. **Reconcile against source systems on a stakes-weighted cadence, and sweep open loops daily for money/health/house topics.** Memory is a cache; Gmail/calendar/bank are truth. Mismatches supersede memory, flag dependents, and feed metrics — memory never wins an argument with a source system. *(Finance reconciliation practice; TMS dependent retraction; §5.1 synthesis.)*
9. **Git-version the entire memory tree, push off-VM every pass, and mechanically forbid deletion from the log.** Commits = transaction-time history + reviewable diffs of every consolidation + one-command rollback; the remote push is what "never lost" actually means; the no-delete hook is what "append-only" actually means. *(Letta MemFS; Claude Code files-on-disk; repo-native memory practice.)*
10. **Keep the always-loaded layer tiny and pointer-shaped, retrieve everything else just-in-time by exact ID, entity, and date — and measure with canaries.** ≤200-line/25 KB index (Claude Code budget), topic files read whole on relevance, logs grepped; monthly canary questions (current / superseded / absent) detect silent drift before the user does. *(Anthropic context engineering + context-rot evidence; LongMemEval abstention design.)*

---

## Could not verify

- **OpenAI and Anthropic consumer-memory internals.** Storage format, extraction/conflict mechanics, and retrieval for ChatGPT Dreaming V3 and Claude topic memory are undisclosed; only interaction contracts and evaluation objectives are documented. All statements about them above are limited to vendor-published behavior, and secondary reporting of OpenAI's FAQ (marathon/ankle example, 30-day deleted-memory log retention, conversation-deletion not deleting derived memories) could not be confirmed against the FAQ directly in this run.
- **Cross-vendor benchmark standings.** LoCoMo/LongMemEval scores for Mem0, Zep, Letta, and Hindsight conflict across vendor publications (each disputes the others' methodology); no independent replication at the claimed levels was found. This report uses benchmarks only qualitatively.
- **Compaction-loss magnitudes.** The ~60% fact-loss and 54% constraint-erosion figures come from a single March 2026 preprint (arXiv:2603.17781) and the fabrication case from a single July 2026 preprint (arXiv:2607.13071); neither is peer-reviewed as of research date. Direction is corroborated by the Zep paper's recursive-summarization baseline (35.3% DMR) and Chroma's context-rot results, but exact percentages should be treated as indicative, not established.
- **Cognee contradiction/supersede semantics.** No primary documentation of temporal invalidation or contradiction handling was found; the negative finding rests on one independent code-level analysis (Apr 2026) plus absence from Cognee's own materials. Cognee may have added mechanisms since.
- **LangMem's current maintenance status** rests on one 2026 code audit (package unreleased since Oct 2025); LangChain has not, in sources found, formally deprecated it.
- **External source-system reconciliation (§5.1, §6.6 daily job)** is a synthesis: every component is published, but no vendor system in §1 documents reconciling agent memory against live Gmail/calendar/bank sources. It is recommended on the strength of finance-reconciliation and durable-execution practice, not on a published agent-memory evaluation.
- **Claude consumer-memory details** (topic model, per-Project scoping, sensitive-topic exclusions) come from detailed secondary summaries of Anthropic's help center read in Nov 2026, not from the help-center pages read directly in this run; the Claude *Code* file system, by contrast, was verified live in primary docs.

## Sources

**Verified live (read in full or in part via browser, 2026-11-21):**
- Anthropic — *Effective context engineering for AI agents* (2025-09-29, upd. 2026-10-18) — https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Anthropic — *How Claude remembers your project* (Claude Code docs, upd. 2026-11-21) — https://code.claude.com/docs/en/memory?ref=pharaoh.so
- OpenAI — *Dreaming: Better memory for a more helpful ChatGPT* (2026) — https://openai.com/index/chatgpt-memory-dreaming/
- Rasmussen et al. (Zep AI) — *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*, arXiv:2501.13956 — https://arxiv.org/pdf/2501.13956
- Letta — *Sleep-time Compute* (2025-04-21) — https://www.letta.com/blog/sleep-time-compute/

**Index (search-result reads, 2026-11-21):**
- Packer et al. — *MemGPT: Towards LLMs as Operating Systems*, arXiv:2310.08560 (via paper notes and Letta documentation summaries)
- Chhikara et al. — *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*, arXiv:2504.19413 — https://arxiv.org/abs/2504.19413 (via paper analyses); Mem0 2026 ADD-only algorithm and evaluation docs — https://github.com/mem0ai/mem0/blob/HEAD/docs/core-concepts/memory-evaluation.mdx ; https://aiagentmemory.org/articles/what-is-mem0-ai/
- LangChain — *LangMem SDK for agent long-term memory* — https://www.langchain.com/blog/langmem-sdk-launch ; LangMem/LangGraph audit — https://github.com/markyx316/qmine/blob/HEAD/docs/research/langgraph-memory.md ; ReflectionExecutor notes — https://github.com/pogan314/logan-mem/blob/HEAD/docs/wiki/seed-repos/langmem.md
- Graphiti deep dives — https://github.com/a7um/agentmemorybook/blob/HEAD/src/providers/zep.md ; https://github.com/rorosaga/cicada/blob/HEAD/docs/goals/d2-research/graphiti-temporal-kg.md ; node-versioning caveat — https://github.com/ruihaomei/aptuni/blob/HEAD/docs/research/upstream/graphiti.md
- Letta MemFS / filesystem evidence — https://github.com/carsteneu/ai-memory-comparison/blob/HEAD/evidence/letta.md ; file-based consolidation survey — https://github.com/bchabros/garmin-coach/issues/55
- Cognee — https://github.com/razpetel/research-catalogue/blob/HEAD/research/catalogue/2026-02-19-cognee.md ; code analysis — https://github.com/kzndotsh/companmem/blob/HEAD/third-party/agentic-memory/ANALYSIS-cognee.md ; https://www.lancedb.com/blog/case-study-cognee
- Zahn & Chana — *Facts as First-Class Objects: Knowledge Objects for Persistent LLM Memory*, arXiv:2603.17781 — https://arxiv.org/html/2603.17781v1 (preprint)
- Tamba — *Compaction as Epistemic Failure*, arXiv:2607.13071 — https://arxiv.org/html/2607.13071v2 (preprint)
- Anthropic — *Automatic context compaction* cookbook — https://platform.claude.com/cookbook/tool-use-automatic-context-compaction ; compaction strategies survey — https://fast.io/resources/ai-agent-memory-compaction-strategies/
- Durable execution for agents — https://dzone.com/articles/durable-execution-ai-agents ; transaction-log-for-agents synthesis — https://forum.langchain.com/t/what-is-the-equivalent-of-a-transaction-log-for-agent-systems/3986
- Cline Memory Bank — https://fast.io/resources/cline-memory-bank-guide/ ; https://fast.io/resources/cline-claude-code-memory-comparison/ ; https://github.com/spicy97/spicy97repo/blob/HEAD/.clinerules/skills/cline-memory-bank/SKILL.md ; repo-native memory — https://dev.codemyspec.com/blog/repo-native-memory ; coding-agent memory landscape — https://github.com/muslewski/memory-atlas/blob/HEAD/.claude/research/2026-07-17/r3-ai-agent-memory.md
- Bitemporal modeling — https://tdwi.org/blogs/data-101/2026/05/what-is-temporal-data-modeling.aspx ; https://grimoire.fintechengineer.io/chapters/data-infrastructure/bitemporal-data-patterns.html
- Truth maintenance — https://en.wikipedia.org/wiki/Truth_maintenance_system ; TMS-for-LLM practitioner mapping — https://benthomasson.com/ai/tools/beliefs/classical-ai/classical-ai-solved-your-llms-problems/ ; W3C PROV — https://www.w3.org/TR/2011/WD-prov-dm-20111018/
- Negative claims / open-world — http://reliablecontext.com/articles/pdfs/unknown-vs-false-open-world-systems.pdf ; https://dev.to/swapnanilsaha/agents-never-remember-what-isnt-there-1ad ; https://databaselens.com/articles/a-missing-knowledge-graph-fact-can-remain-unknown/
- Memory types — CoALA, arXiv:2309.02427 (via https://atlan.com/know/types-of-ai-agent-memory/) ; Generative Agents, arXiv:2304.03442 (via paper notes, e.g. https://github.com/agent-persona/personas-pipeline/blob/HEAD/eval_framework/research/analysis/01_generative_agents.md) ; LangMem type mapping — https://www.langchain.com/blog/langmem-sdk-launch
- Hierarchical summarization — RAPTOR, arXiv:2401.18059 (via https://github.com/adamcelove/context-efficient-wiki/blob/HEAD/entities/ai-memory/raptor.md)
- Verification — CiteCheck, arXiv:2605.27700 — http://arxiv.org/html/2605.27700 ; ScientistOne Chain-of-Evidence, arXiv:2605.26340 — https://arxiv.org/html/2605.26340 ; OWASP LLM07 summary — https://www.softwaresecurity.com/domains/ai-emerging/llm-security/llm-misinformation/
- Benchmarks — LoCoMo, arXiv:2402.17753; LongMemEval, arXiv:2410.10813 (via evaluation survey https://github.com/tombedor/blog/blob/HEAD/research/approaches-to-agent-memory/evaluation-techniques.md)
- Claude consumer memory (secondary summaries of Anthropic help center) — https://knowledgework.ai/guides/claude-memory ; https://past.dev/blog/claude-memory.md
