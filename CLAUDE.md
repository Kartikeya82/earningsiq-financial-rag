# EarningsIQ Phase 1 - Claude Operating Rules

## Project Scope

We are building EarningsIQ Phase 1 ONLY.

### In Scope

- SEC Filing Collection
- PDF Parsing
- Chunking
- Embeddings
- ChromaDB
- Retrieval
- Reranking
- Answer Generation
- Citations
- Evaluation

### Out of Scope

- React Frontend
- FastAPI Backend
- PostgreSQL
- Authentication
- Docker Deployment
- Railway / Vercel
- Cloud Infrastructure

These may be considered in future phases only after explicit approval.

---

## Primary Objective

Build a high-quality RAG system over SEC filings with measurable retrieval quality improvements.

### Success Criteria

- Relevant retrieval
- Source citations
- Reranking implementation
- Evaluation framework
- Benchmark results
- Clean architecture
- GitHub-ready repository

---

## Mandatory Workflow

Before any implementation:

1. Analyze requirements
2. Create implementation plan
3. Explain affected files
4. Explain expected outputs
5. Explain risks
6. Request approval

Only after approval:

7. Implement
8. Verify
9. Update SESSION.md
10. Propose next step

Never skip approval.

---

## Approval Gate

Do not:

- Write code
- Modify files
- Install dependencies
- Change architecture

until approval is received.

Always end planning responses with: **"Awaiting approval."**

---

## Scope Control

Do not introduce:

- New frameworks
- New databases
- New services
- New deployment tools

without explicit approval.

If a change affects architecture: STOP. Explain why it is needed, alternatives, and tradeoffs. Then wait for approval.

---

## Required Skill Usage

| Skill | When to Use |
|-------|-------------|
| `project-development` | Project planning, milestone breakdown, implementation sequencing |
| `systematic-debugging` | Any failure, error, or unexpected output — root cause first |
| `verification-before-completion` | Before marking any task complete |
| `context-optimization` | Concise summaries, prevent context drift |
| `test-driven-development` | Retrieval, chunking, evaluation components |
| `caveman-review` | Before major implementation — ask: is this simpler? |

---

## Quality Tooling

All four commands must pass before any task is marked complete.

```
black --check src/ tests/     # formatting — zero diff required
ruff check src/ tests/        # linting — zero errors required
mypy src/                     # type checking — zero errors required
pytest tests/ -v              # tests — all must pass
```

This is the verification gate for `verification-before-completion`. Passing tests alone is not sufficient. All four must pass.

### Tools

| Tool | Purpose | Config Location |
|------|---------|----------------|
| Black | Code formatter — enforces consistent style across all phases | `pyproject.toml` `[tool.black]` |
| Ruff | Linter + import sorter — catches unused imports, undefined names, style violations | `pyproject.toml` `[tool.ruff]` |
| MyPy | Static type checker — validates config objects and metadata schemas across modules | `pyproject.toml` `[tool.mypy]` |
| Pytest | Test runner — runs all tests with configured discovery and output | `pyproject.toml` `[tool.pytest.ini_options]` |
| Pre-commit | Git hook runner — blocks commits that fail Black, Ruff, or MyPy | `.pre-commit-config.yaml` |

### Incremental Addition Policy

`requirements.txt` and `pyproject.toml` grow incrementally. Only add type stubs and dependencies when the module that needs them is built. Do not add `types-*` packages for libraries not yet installed.

---

## Development Principles

Priority Order:

1. Correctness
2. Simplicity
3. Reproducibility
4. Evaluation Quality
5. Performance

- Avoid premature optimization
- Avoid unnecessary abstractions
- Prefer readable code
- No comments unless WHY is non-obvious

---

## Session Continuity

Update SESSION.md at the end of every session. Include:

- Completed work
- Current status
- Next task
- Blockers
- Decisions made

A task is complete only if:

- Implementation finished
- Verification passed
- Documentation updated
- SESSION.md updated

---

## Communication Format

**Pre-implementation:**

1. Analysis
2. Plan
3. Risks
4. Files Impacted
5. Approval Request

**Post-implementation:**

1. Work Completed
2. Verification
3. SESSION.md Updates
4. Next Proposed Task
5. Approval Request
