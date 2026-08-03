# OCS Email Triage — Project Reference

Last updated: Aug 2026  
Branch: `main` (merged from `cursor/enhance-triage-pipeline`)  
Repo: private (`Yash04dsr/iitd_mail`)

Use this file as the handoff / next-steps reference. The full chat history is not needed here.

---

## Goal

Every morning, pull last ~24h of placement-inbox emails, skip already-handled threads, classify (hiring / query / skip), and save **draft replies** for human review. Nothing auto-sends. All LLM work stays local (privacy).

---

## Current Status

| Area | Status | Notes |
|------|--------|--------|
| Offline triage from JSON | Working | `run_triage.py --offline --input …` |
| Live IMAP fetch (personal test ID) | Working | Credentials in `.env` (gitignored) |
| Drafts → IMAP folder | Working | Folder: `OCS-Triage-Drafts` |
| Threaded drafts (Reply-style) | Working | `In-Reply-To` / `References` + From = login |
| Hiring template reply | Working | Portal + INF/JNF + loop contact |
| Query reply (RAG + LLM) | Working | Needs quality/speed tuning |
| Round-robin CTM/EXE looping | Working | `assignment_tracker.json` |
| Sent-folder “already replied” | Working (live only) | Match `In-Reply-To` / `References` |
| Placement-cell credentials | Not deployed | Still testing on personal ID |
| Cron / daily schedule | Not set | |
| Answer quality at scale | Partial | phi4-mini slow on fat prompts |

---

## Architecture (short)

```
IMAP / JSON export
    → fetch / load emails
    → skip if reply headers OR Sent/Drafts already answered (live)
    → classify (intent → spam if hiring)
    → draft:
         hiring → template
         query  → RAG top-k + Ollama + timeline inject + link safety net + signoff
    → save draft to IMAP or local JSON
    → log under logs/
```

### Modules

| File | Role |
|------|------|
| `run_triage.py` | Orchestrator |
| `email_fetcher.py` | IMAP fetch + `is_already_replied()` |
| `classify.py` | Intent + spam via LLM |
| `draft_reply.py` | Hiring template + query generation + contacts |
| `knowledge_base.py` | PDF chunk → embed → `.npz` retrieve |
| `save_draft.py` | IMAP APPEND / local JSON |
| `config.yaml` | Team, folders, model, blocked domains |
| `prompts/` | Intent, spam, query, few-shot |
| `DOC_FOR REFERENCE/` | Policy PDFs (PhD Brochure skipped from index) |

### Models (Ollama)

| Purpose | Model | Size |
|---------|--------|------|
| Chat / classify / query | `phi4-mini` | ~2.5 GB |
| Embeddings | `batiai/qwen3-embedding:0.6b` | ~494 MB |

Index files (rebuild only if PDFs / embed model / chunking change):

- `kb_index.npz`
- `kb_chunks.json` (~552 chunks including OCS Brochure)

---

## Reply Rules (product decisions)

1. **Drafts only** — never auto-send.
2. **Answer only what was asked** — no unsolicited slotting / process dumps.
3. **Every reply** should mention portal registration + correct INF (intern) / JNF (full-time).
4. Portal + tutorial URLs should appear **in the body naturally**; code has `_ensure_links()` if LLM drops them.
5. Timeline dates are **hardcoded** (`_TIMELINE_BLOCK`) when query looks timeline-related — LLM must not invent dates.
6. Loop **only CTMs + EXEs**, fair round-robin via `assignment_tracker.json`.
7. Format: `Name (CTM@OCS IIT Delhi, phone)` or `Executive@OCS IIT Delhi`.
8. Never say “external recruiter”.
9. Never disclose CTC, placement %, student lists, company lists, etc.
10. Never explain internal slotting unless asked (then deflect to policy / coordinator).

### Links (canonical)

- Portal: `https://ocs.iitd.ac.in/portal/recruiter/auth`
- Tutorial: `https://owncloud.iitd.ac.in/nextcloud/index.php/s/8WAXMCBZ63zqiaP`

---

## How to run

```bash
# Activate venv
cd "/Users/yash/Desktop/Sem 8/OCS/iitd_mail"
source .venv/bin/activate

# Ensure Ollama is up + models present
ollama list   # expect phi4-mini + batiai/qwen3-embedding:0.6b

# Offline (JSON dump of placement mail)
python run_triage.py --offline --input inbox_export.json --sample 10

# Dry-run classify only
python run_triage.py --offline --input inbox_export.json --sample 10 --dry-run

# Live (personal IMAP → drafts folder)
python run_triage.py --sample 5

# Rebuild RAG index (only when docs/model change)
python -c "from knowledge_base import build_index; build_index()"
```

### Performance tip (M1 8GB)

Close Cursor / Chrome / Google Drive before long generation. Run triage from Terminal.app. Fat prompts made phi4-mini take ~5 min once; trimmed to `num_ctx=2048`, `top_k=4`, body[:1000].

---

## Config to change on placement Mac

In `config.yaml` / `.env`:

- `from_address` → placement mailbox
- `IITD_LOGIN` / `IITD_PASSWORD` → placement credentials
- Confirm `imap.drafts_folder` exists (`OCS-Triage-Drafts`)
- Confirm Sent folder name is still `Sent`
- Copy `assignment_tracker.json` if continuing fair rotation; delete to reset

**Do not commit:** `.env`, `*.json` email dumps, `*.xlsx`, `kb_*.npz` / large brochures if re-added to git carefully.

---

## Known issues / open polish

1. **Prompt conflict** in `prompts/query_response.txt`: rule 7 asks LLM to include portal URLs; last line says do not add links. Intent = weave naturally; sign-off is code-only. Clean this wording next.
2. **phi4-mini latency** still high when RAG + few-shot are large — may need shorter few-shots or rule-based prefilter.
3. **Offline mode** cannot do Sent-folder check — only `Re:` / quoted-body heuristics.
4. **Deploy** to placement inbox not done yet.
5. **Optional later:** rule-based junk filter before LLM, more few-shots, query rewrite, hybrid BM25+embed (not re-ranker on 8GB).

---

## Next steps (fill as you decide)

Use this section when you continue — tick / add items:

- [ ] Clean query prompt (natural portal copy vs “no links” contradiction)
- [ ] Re-test Brinton-style internship + timeline reply (quality + latency)
- [ ] Switch live test to placement credentials when ready
- [ ] Daily cron / launchd on placement Mac
- [ ] Staff walkthrough: review `OCS-Triage-Drafts` → Send
- [ ] _(add next instruction here)_

---

## Quick file map for edits

| Change this… | Edit… |
|--------------|--------|
| Model name | `config.yaml` → `ollama.model` |
| Who gets looped | `config.yaml` → `team.ctm` / `team.exe` + `looping_roles` |
| Reply tone / rules | `prompts/query_response.txt` |
| Past-style examples | `prompts/few_shot_examples.txt` |
| Timeline dates | `draft_reply.py` → `_TIMELINE_BLOCK` |
| Portal / tutorial URLs | `draft_reply.py` → `_PORTAL_URL` / `_TUTORIAL_URL` |
| RAG skip files | `knowledge_base.py` → `_SKIP_FILES` |

---

## Decision log (short)

| Decision | Choice | Why |
|----------|--------|-----|
| Local LLM host | Ollama | Simple, transferable |
| Chat model | phi4-mini (was gemma3:4b) | Better instruction following on 8GB |
| Embeddings | qwen3-embedding:0.6b | Best score that fits with chat model |
| Action | IMAP drafts only | Human review |
| Contacts | CTM + EXE only, round-robin | Fair load |
| Timeline | Hardcoded inject | Stop date hallucination |
| Handled threads | Sent `In-Reply-To` match | Matches IITD Roundcube headers |
| Heavy frameworks | No Chroma / no TurboLLM / no oMLX yet | 8GB constraints |
