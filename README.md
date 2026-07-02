# CV Assistant — MVP

> Streamlined deployment version of [CV Assistant](https://github.com/dungken/cv_assistant) — an intelligent CV analysis tool that scores your resume across 8 dimensions, suggests improvements with concrete learning paths, and surfaces matching job opportunities.
>
> **🌐 Live demo**: _(deploying — link will be added)_

## What this MVP does

- **Upload CV** (PDF/DOCX) → entities auto-extracted via LLM
- **Multi-criteria Freshness Score** — 8 dimensions, formula-explained, with actionable tips
- **Market Intelligence** — top trending skills, salary distribution, role demand
- **Opportunity Window** — JDs matching your CV, with application status tracking
- **Personalized advisor** — Groq Llama 3.3-70B generates concrete improvement tips with links to courses/certs

## Architecture

Modulith deployment optimized for free-tier infrastructure:

```
Cloudflare Pages (frontend)  →  Render (backend FastAPI)  →  Neon Postgres
                                          ↓
                                    Groq LLM API
```

Code is organized as separable modules (`routers/`, `services/`) so it can be split into independent microservices when scaling. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | React 19 + Vite + TypeScript + Tailwind | Modern, fast HMR, small bundle |
| Backend | FastAPI + SQLAlchemy + Pydantic | Async Python, strong typing |
| Database | PostgreSQL + JSONB | Already supports vector via pgvector if needed |
| Auth | JWT email-only (demo) | Simple, sufficient for portfolio |
| LLM | Groq Llama 3.3-70B (free tier) | Replaces local NER mBERT + powers tips |
| Hosting | Cloudflare Pages + Render + Neon | All free tier, no credit card |
| Monitoring | UptimeRobot + Sentry | Free tier covers MVP needs |

## Local development

Prerequisites: Docker + Docker Compose + Node.js 22+

```bash
# 1. Clone and setup
git clone https://github.com/dungken/cv-assistant-mvp.git
cd cv-assistant-mvp
cp .env.example .env
# edit .env with your CHAT_GROQ_API_KEY (free at https://console.groq.com)

# 2. Start backend + database
docker compose up -d
# wait ~10s, then check: open http://localhost:5002/docs

# 3. Start frontend (separate terminal)
cd frontend
cp .env.example .env.local
npm install
npm run dev
# open http://localhost:5173
```

## Deployment

See [docs/DEPLOY.md](docs/DEPLOY.md) for step-by-step deployment to Cloudflare Pages + Render + Neon.

## Security

See [docs/SECURITY.md](docs/SECURITY.md) for rate-limiting, CORS, secrets management.

## Project structure

```
cv-assistant-mvp/
├── frontend/      Cloudflare Pages target (Vite SPA)
├── backend/       Render target (FastAPI modulith)
│   ├── routers/   Feature modules — auth, cv, freshness, opportunity, market_intel
│   ├── services/  Business logic — freshness_engine, opportunity_window, advisor, ...
│   └── models/    SQLAlchemy + Pydantic schemas
├── crawler/       Local-only JD crawler (manual run, push to Neon)
└── docs/          Deployment, architecture, security docs
```

## License

MIT — see [LICENSE](LICENSE).

## Credits

Built as MVP demo for the thesis project [CV Assistant](https://github.com/dungken/cv_assistant) at University of Transport and Communications HCMC.