# AgentForge

[中文](./README.md) · [Demo video](https://github.com/zwx8/AgentForge/releases/tag/v0.4.0-showcase) · [License](./LICENSE)

**An AI Agent autonomous R&D / engineering platform**: turn a natural-language brief into a standalone Python Agent project through planning review, an objective acceptance contract, sandboxed tests, bounded repair, and a downloadable ZIP.

> A portfolio-grade **build & verification platform** with small runnable prototypes — **not** a scaled production SaaS.

Source is public for technical review and local reproduction. **Commercial use requires written permission** — see [LICENSE](./LICENSE).

---

## What it focuses on

Most Agent demos stop at chat. AgentForge targets a full loop:

**requirement → project plan → acceptance contract (frozen & reviewed before coding) → codegen → test / bounded repair → sandbox acceptance → delivery**

- Fail-closed gates: objective assertions, Docker isolation, deterministic ModelGateway mocks, checkpoint resume  
- Engineering fallbacks: deterministic heal / reconcile for known platform false positives  

---

## Pipeline (V2)

`preflight → design → project_planning → acceptance_planning → acceptance_review → codegen → testing_and_repair → acceptance → export`

| Stage | Role |
|------|------|
| ProjectPlan | Dynamically plans a standalone Python project |
| Semantic review | Reviews the plan against the brief |
| AcceptancePlan | Freezes black-box acceptance before implementation |
| Independent acceptance review | Separate reviewer; only flips known platform false positives |
| Codegen / Repair | File-by-file generation with bounded repair |
| Sandbox acceptance | Docker runs; model cases use the local mock gateway |
| Export | Checkpoint + ZIP; the target project runs without the platform |

Platform tests under `backend/tests` (see [docs/TEST_REPORT.md](docs/TEST_REPORT.md)) cover **platform contracts**, not “N production agents already shipped.”

---

## Showcase prototypes

| Area | Notes |
|------|------|
| Ticket routing | Rules / priority + mockable drafts + batch summary |
| Local KB RAG | Retrieve + cite / explicit refusal |
| Ops diagnosis | Read-only tools + multi-turn stubbed host/log/metrics |

Lab / pilot scale (local data, mockable models, CLI).

---

## Demo

~2-minute walkthrough:  
https://github.com/zwx8/AgentForge/releases/tag/v0.4.0-showcase  
(`AgentForge_demo_2min.mp4`)

Featured case: local knowledge-base Q&A with acceptance frozen before codegen, independent review, sandbox citation/refusal checks, and a downloadable project ZIP.

---

## Stack

Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2.0 · PostgreSQL · LangGraph-style multi-stage pipeline · Docker sandbox · optional Next.js workbench · uv / pytest / Ruff

---

## Layout

```text
backend/app/   agents · api · sandbox · schemas · services …
frontend/src/  workbench + API proxy
migrations/    Alembic
docs/          architecture · ops · tests · releases
examples/      sample specs
scripts/       local checks
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md), and [docs/README.md](docs/README.md).

---

## Quick start (Windows)

Full guide: [docs/OPERATIONS.md](docs/OPERATIONS.md).

```powershell
uv sync
Copy-Item .env.example .env
# Configure AGENTFORGE_API_KEY / LLM / target model — never commit real secrets

docker compose up -d postgres
uv run alembic upgrade head
uv run uvicorn backend.app.main:app --reload
```

- Health: http://127.0.0.1:8000/health  
- Docs: http://127.0.0.1:8000/docs  
- Main path: `POST /api/v1/agent-builds/v2`, or the `frontend` workbench  

```powershell
uv run pytest -q
```

---

## Boundaries

| Demonstrated here | Not claimed |
|-------------------|-------------|
| Multi-stage autonomous build with gates | Enterprise one-click production platform |
| Objective acceptance + sandbox judging | Any brief succeeds first try |
| Large automated platform regression | Generated agents in customer production |
| Vertical mini-prototypes end-to-end | Multi-tenant SaaS / SLA ops |

---

## License

[LICENSE](./LICENSE) — view, clone, and run locally; **commercial use needs written permission**.
Contact via repository Issues for licensing or collaboration.
