# WikiTrail

**English** | [简体中文](README_CN.md)

> Navigator-based LLM Wiki for Chinese knowledge bases.
> Hub pages are signposts, never evidence — every answer cites `file:line`.

---

## What makes it different

Most LLM Wiki projects compile your documents into wiki pages **and then use those pages as the answer**.

WikiTrail does the opposite:

- **Hub pages never enter the evidence pool.** The AI-written summary on a hub page is a locator only — it is explicitly marked as non-citable.
- **Every answer goes back to the source.** Citations resolve to a real file and line number you can open and verify.
- **The decision model is a navigator, not a ranker.** It does not score every candidate once and pick the top ones. It walks: *Is this page enough? Is the next hop worth it? Which pages should I read next?* — bounded to 3 hops / 8 pages.

## Three hard constraints

| Constraint | How |
|---|---|
| Source notes are read-only | SHA-256 compared before and after every build. Not one byte changes. |
| Evidence is verifiable | Citations resolve to `file:line`. No hub-page summaries in the answer. |
| Measured, not claimed | 36 evaluation questions split into in-KB / out-of-KB buckets. Every version v2→v9 has an attribution chain. |

## Architecture

```
Source notes (read-only)
   │
   ├─ RAG line ──── chunk → 4-way retrieval → rerank → section backfill → answer
   │
   └─ Wiki line ─── term extraction → LLM refinement → merge → hub page generation → index
                      │
                      └─ at query time: decision model walks the graph
                           start page → judge → hop → judge → … → converged
                           evidence is always taken from source text;
                           hub pages only point the way
```

Both lines are developed and verified independently, and merged only after each stands on its own. No premature coupling for the sake of reuse.

## Measured results

36 questions, navigator engine, in-KB bucket (28 questions):

| Metric | Value |
|---|---|
| Citation precision | **98.21%** |
| Citation hit rate | 100% |
| Decision hit rate | 100% |
| Invalid citations | **0** |
| Out-of-KB bucket (8 questions) | Correct refusal 100% |

## Quick start

Requires Python 3.12.

```bash
pip install -r requirements.txt
cp kb_settings.example.json kb_settings.json   # then fill in your keys
```

Build the index from your notes:

```bash
python kb_cli.py
```

Start the web UI:

```bash
python kb_web.py
```

Open the local address printed in the terminal. The web UI can register multiple local knowledge base folders.

## Two model keys, and they are not the same

| | What | If missing |
|---|---|---|
| Answer model | Any OpenAI-compatible endpoint (defaults to DeepSeek) | Cannot answer — core feature unavailable |
| Decision model | Any service implementing `/v1/systemone` (cloud or self-hosted) | **No error.** Silently degrades to "let the answer model pretend to decide" — slower, more expensive, measurably worse |

`dt_base_url` and `dt_model` have **no defaults in code** on purpose. Hard-coding them once meant that cloning the repo produced something that could not run, and when a platform quietly retired a model, the system degraded silently.

To check whether the decision model is actually in use, look at `decision_tokens` in the response — if it is 0, you are on the degraded path.

## Configuration

Priority: environment variables > `kb_settings.json` > defaults.

| Setting | Env var | Description |
|---|---|---|
| `vault_root` | `KB_VAULT_ROOT` | Root of the knowledge base |
| `excluded_dir_paths` | — | Directories to exclude, relative to the vault root |
| `note_type_rules` | — | `[[path_prefix, type]]` pairs; type is one of 知识页/概念/实体/目录 |
| `llm_api_key` / `llm_base_url` / `llm_model` | `KB_LLM_*` | Answer model |
| `dt_api_key` / `dt_base_url` / `dt_model` | `KB_DT_*` | Decision model — **must be filled in** |
| `user_dict_paths` | — | Your own jieba dictionaries |

## Tokenization

Building the index starts by cutting notes into candidate terms. This uses **jieba**, for one reason that matters:

> The retrieval side already uses jieba. If building and retrieval cut text differently, the same concept gets tokenized two ways and retrieval silently fails.

The cost: **domain words must come from a dictionary.** jieba does not know "microservice" (it splits into "micro + service"). The repo ships a small seed dictionary of ~100 general tech/enterprise terms. For your own domain, point `user_dict_paths` at your own dictionary — someone else's industry terms should not live in this repo.

## Project layout

| Path | Purpose |
|---|---|
| `kb_search/` | RAG line — retrieval, rerank, section backfill |
| `kb_ingest/` | Wiki line — term extraction, refinement, hub page generation |
| `kb_retrieval/` | Wiki line — navigator, evidence, answer composition |
| `kb_core/` | Shared — decision provider, configuration |
| `tools/` | Evaluation, diagnostics, maintenance |

## License

Apache-2.0 (to be finalized).