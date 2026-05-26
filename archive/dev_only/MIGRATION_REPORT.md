# PolicyGPT Version 8 Runtime Hardening Report

## Scope

Objective completed: harden the backend for a Python 3.12 target without changing application behavior, while improving startup diagnostics, reload stability, offline tolerance, and dependency hygiene.

Current local verification date: 2026-05-13
Current local interpreter observed before migration verification: Python 3.14.3
Target runtime after migration: Python 3.12.x

## Compatibility Matrix

| Target Python | Component | Pinned version | Compatibility status | Risk | Replacement / recommendation |
| --- | --- | --- | --- | --- | --- |
| 3.12.x | Python runtime | 3.12.x | Recommended target | Low | Recreate `.venv` with Python 3.12 before production use |
| 3.12.x | fastapi | 0.135.1 | Stable and pinned | Low | Keep pinned |
| 3.12.x | pydantic | 2.12.5 | Stable and pinned | Low | Keep v2-only usage |
| 3.12.x | uvicorn | 0.42.0 | Stable and pinned | Low | Keep pinned |
| 3.12.x | watchfiles | 1.1.1 | Stable on 3.12; risky on 3.14 | Medium | Keep pinned via runtime; avoid Python 3.14 |
| 3.12.x | sqlalchemy | 2.0.48 | Stable and pinned | Low | Keep pinned |
| 3.12.x | PyMySQL | 1.1.2 | Stable and pinned | Low | Keep pinned |
| 3.12.x | qdrant-client | 1.17.1 | Stable and pinned | Low | Keep pinned |
| 3.12.x | langchain-core | 1.4.0 | Stable on 3.12 | Medium | Keep pinned; monitor upstream Pydantic internals |
| 3.12.x | langchain-community | 0.4.1 | Stable on 3.12 | Medium | Keep pinned; monitor upstream transitive cleanup |
| 3.12.x | langchain-huggingface | 1.2.2 | Stable and pinned | Low | Keep pinned |
| 3.12.x | langchain-text-splitters | 1.1.1 | Stable and pinned | Low | Keep pinned |
| 3.12.x | langchain-classic | transitive only | Legacy transitive dependency | High | Remove from direct requirements; fully remove when `langchain-community` stops requiring it |
| 3.12.x | sentence-transformers | 5.3.0 | Stable and pinned | Low | Keep pinned |
| 3.12.x | transformers | 5.8.0 | Stable and pinned | Low | Keep pinned |
| 3.12.x | torch | 2.11.0 | Stable and pinned | Medium | Keep pinned; validate wheel availability in new Python 3.12 env |
| 3.12.x | scikit-learn | 1.8.0 | Stable and pinned | Low | Keep pinned |
| 3.12.x | scipy | 1.17.1 | Stable and pinned | Low | Keep pinned |
| 3.12.x | PyMuPDF | 1.27.2.2 | Stable and pinned | Low | Keep pinned |
| 3.12.x | pypdf | 6.9.1 | Stable and pinned | Low | Keep pinned |
| 3.12.x | requests | 2.32.5 | Stable and pinned | Low | Keep pinned |
| 3.12.x | urllib3 | 2.6.3 | Stable and pinned | Low | Keep pinned |
| 3.12.x | openai | 2.28.0 | Stable and pinned | Low | Keep pinned |
| 3.12.x | supabase | 2.28.3 | Optional cloud-sync dependency | Medium | Keep optional; backend now falls back safely when unavailable |

Notes:
- The current codebase does not need the top-level `langchain` package, so it was intentionally not added.
- `langchain-classic` was removed from direct requirements, but it still appears as a transitive risk through `langchain-community`.

## Modified Files

- `backend/app.py`
- `backend/config.py`
- `backend/core/system_runtime.py`
- `backend/rag/logging_utils.py`
- `backend/rag/rag_prompts.py`
- `backend/rag/reranking.py`
- `backend/rag/vector_runtime.py`
- `backend/rag/vector_store.py`
- `backend/routes/health.py`
- `backend/routes/system.py`
- `backend/runtime_diagnostics.py`
- `backend/services/rag_metrics.py`
- `backend/services/supabase_storage.py`
- `backend/startup.py`
- `.env.example`
- `README.md`
- `requirements.txt`
- `requirements-dev.txt`
- `tests/test_adversarial.py`

## Removed From Direct Manifest

The old `requirements.txt` was a freeze dump that mixed runtime, test, build, telemetry, and many unused transitive packages together. The direct manifest was reduced to the actual backend surface area and removed direct references to:

- `langchain-classic` as a top-level requirement
- `langchain-chroma`
- `langchain-openai`
- `langgraph`, `langgraph-checkpoint`, `langgraph-prebuilt`, `langgraph-sdk`
- `chromadb`
- `kubernetes`
- `opentelemetry-*`
- `langsmith`
- `build`, `pyproject_hooks`
- `bert-score`, `rouge_score`, `nltk`
- `matplotlib`, `pandas`
- many transitive-only packages that are now resolved indirectly by pip instead of pinned as if they were application dependencies

## Upgraded / Hardened Behavior

- Startup moved from import-time side effects to a FastAPI lifespan flow.
- Background warmup is now idempotent, so `--reload` no longer double-starts warmup threads in-process.
- Durable queue startup moved behind the same guarded startup path.
- Embedding initialization now uses explicit singleton state with lazy loading and cached status reporting.
- Heavy `sentence-transformers` imports were pushed off the app import path where possible, reducing cold import time substantially.
- Supabase is now treated as optional runtime infrastructure instead of silently relying on hardcoded defaults.
- Health endpoints now expose startup diagnostics, compatibility warnings, embedding state, and Supabase state.
- Logging now uses a structured format with category tagging for startup, vector, embeddings, sync, API, warnings, and errors.

## Verification Results

- Backend source compiled successfully with `compileall`.
- Backend startup route verified in normal mode.
- Backend startup route verified in `uvicorn --reload` mode.
- Backend tests: `58 passed, 1 warning`.

Observed warning during tests:
- `qdrant-client` emitted a compatibility/version warning when it could not obtain the remote server version. This did not fail the suite.

## Unresolved Risks

- The current local `.venv` is still Python 3.14.3. The code now reports that as unsupported, but the environment itself still needs to be recreated on Python 3.12 for the target state to be fully realized.
- `langchain-classic` is still pulled transitively by `langchain-community` and therefore remains an upstream risk until that dependency edge is removed.
- `supabase` is pinned in the manifest but was not installed in the current local environment during verification; the backend now degrades safely into local-only mode when it is missing or unavailable.
- A full clean-room reinstall of the new runtime manifest on Python 3.12 was not performed in this workspace because the active environment was already provisioned on Python 3.14.

## Future Recommendations

- Recreate the virtual environment with Python 3.12 and reinstall from `requirements.txt` and `requirements-dev.txt`.
- Once `langchain-community` drops the legacy dependency, remove `langchain-classic` from the resolved environment entirely.
- If Supabase sync is required in production, install and validate `supabase==2.28.3` in the new Python 3.12 environment.
- Consider moving optional evaluation-only metric packages into a separate extra if those metrics need to be re-enabled later without affecting core runtime stability.
