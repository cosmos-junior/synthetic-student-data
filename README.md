# Privacy-Aware Synthetic Student Data Generation and Evaluation Framework

A full-stack research and software platform for generating synthetic student and institutional tabular datasets and evaluating them across statistical fidelity, empirical privacy risk, and leak-free downstream machine-learning utility.

## Models Compared
- **Gaussian Copula** (`sdv.single_table.GaussianCopulaSynthesizer`)
- **CTGAN** (`sdv.single_table.CTGANSynthesizer`)
- **TVAE** (`sdv.single_table.TVAESynthesizer`)

## Research Aim & Objectives
To design and develop a privacy-aware framework for generating and evaluating synthetic student academic datasets for research and machine-learning applications:
1. Analyze structural, statistical, and relational characteristics of student academic data (`schema.py`, `validation.py`, `profiling.py`).
2. Implement synthetic tabular data generation using Gaussian Copula, CTGAN, and TVAE with deterministic domain post-processing (`generation_utils.py`).
3. Evaluate synthetic datasets across statistical fidelity (`SDMetrics`), empirical privacy risk (`NewRowSynthesis`, `DCRBaselineProtection`, `DisclosureProtection`, nearest-neighbor DCR, duplicate detection, membership inference indicator), and leak-free TRTR/TSTR ML utility (`evaluate_models.py`).
4. Provide a web platform (`backend/` + `frontend/`) enabling authorized users to upload datasets, review/confirm SDV metadata, run experiments, inspect interactive dashboards, and export CSVs and PDF reports.

## Architecture & Repository Structure
- `src/synthetic_data/`: Core ML/data-science pipeline (`schema.py`, `validation.py`, `profiling.py`, `configure_metadata.py`, `generation_utils.py`, `generate_gaussian_copula.py`, `generate_ctgan.py`, `generate_tvae.py`, `evaluate_models.py`, `visualize_evaluation.py`).
- `backend/`: Django + Django REST Framework API (`datasets` app, CSRF-protected HttpOnly cookie auth with bearer-token API compatibility, ownership isolation, Celery/Redis background tasks, ReportLab PDF export, OpenAPI/Swagger at `/api/docs/`).
- `frontend/`: React + TypeScript + Vite + Tailwind CSS + Recharts + TanStack Query + React Router + React Hook Form + Zod hybrid dashboard.
- `tests/`: Automated Python unit tests (`pytest`).
- `docs/`: Technical reports and codebase guides.

## Technology Stack
- **Data Science & ML:** Python 3.11, pandas, NumPy, SDV (`2.2.0`), SDMetrics (`0.33.0`), scikit-learn, Matplotlib, Seaborn
- **Backend:** Django 5, Django REST Framework, Psycopg 3, Celery, Redis, drf-spectacular, ReportLab, SQLite (development) / Supabase PostgreSQL (production)
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React, React Router, TanStack Query, React Hook Form, Zod

## Setup & Running Locally

### Neon production database configuration

Neon CLI setup writes the linked branch's `DATABASE_URL` to `.env.local`.
Set `DJANGO_ENV=production`, `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS`, and
`REDIS_URL` for the production process. Django settings can consume Neon's
`DATABASE_URL` directly and require TLS; split `POSTGRES_*` variables remain
supported for existing deployments.

### 1. Python Environment
```powershell
python -m venv .class
.\.class\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r backend\requirements.txt
```
Copy `.env.example` as a reference and configure values in the backend process environment. Django does not load `.env` files automatically. Local development uses SQLite at `backend/db.sqlite3`; PostgreSQL variables are ignored unless `DJANGO_ENV=production`, so local development does not need database credentials.

### Supabase production database configuration

Supabase PostgreSQL is the intended production database. Obtain the database name, user, password, host, and port from your project's Supabase dashboard; do not copy credentials into source control. Install the backend requirements, including Psycopg 3:

```powershell
pip install -r backend\requirements.txt
```

Set these variables in the production backend environment:

```text
DJANGO_ENV=production
POSTGRES_DB=your_database_name
POSTGRES_USER=your_database_user
POSTGRES_PASSWORD=your_database_password
POSTGRES_HOST=your_supabase_host
POSTGRES_PORT=5432
POSTGRES_SSLMODE=require
```

Production startup fails with a configuration error if any PostgreSQL setting is missing, the port is invalid, or the SSL mode does not require TLS. Supported SSL modes are `require`, `verify-ca`, and `verify-full`; use connection details and certificate requirements supplied by Supabase. The application does not print the password. Production uses a zero-second Django connection lifetime to avoid retaining connections across requests, a conservative setting for direct and pooled connection modes.

Supabase offers direct connections and pooler connections. Use the exact host, port, and username shown for the chosen mode in the dashboard. Direct connections are standard PostgreSQL connections; poolers sit between the application and database and may have mode-specific connection/session behavior. In particular, transaction pooling can differ from direct or session-pooler behavior. Confirm the selected pooler's current Supabase guidance for Django/Psycopg before deployment; this configuration does not hardcode a connection mode or pooler endpoint.

The existing production safeguards still require a strong `DJANGO_SECRET_KEY`, explicit `DJANGO_ALLOWED_HOSTS`, and reachable `REDIS_URL`; HTTPS redirects, secure cookies, and HSTS are enabled. Set `CORS_ALLOWED_ORIGINS` and `CSRF_TRUSTED_ORIGINS` to the actual HTTPS frontend origins. Browser authentication uses an HttpOnly cookie with CSRF protection; `/api/auth/token/` retains JSON bearer-token login for non-browser integrations. Do not use the legacy token endpoint from browser JavaScript. The cookie-backed token lifetime defaults to seven days and can be set with `API_TOKEN_TTL_SECONDS`; refresh rotates the token. Existing browser users must sign in again once after upgrading because stored bearer tokens are removed from browser storage.

Login and registration throttling use Django's configured cache. Development can use local-memory cache; production requires Redis so throttling is shared across workers. `REDIS_URL` configures throttling, while Celery uses the separate `CELERY_BROKER_URL` and `CELERY_RESULT_BACKEND` settings. Keep the frontend and API on the same site (for example `localhost` for both in development) for the default `SameSite=Lax` cookie. Do not put production secrets in source control or expose them through frontend environment variables.

### 2. Backend (Django REST API)
```powershell
# Local development only; do not run with DJANGO_ENV=production.
.\.class\Scripts\python backend\manage.py migrate
.\.class\Scripts\python backend\manage.py createsuperuser
.\.class\Scripts\python backend\manage.py runserver
```

Before running a database-changing command, verify which backend the process environment selects:

```powershell
.\.class\Scripts\python backend\manage.py shell -c "from django.db import connection; print(connection.vendor)"
```

This prints only the configured backend (`sqlite` or `postgresql`) and does not print credentials. In production, independently confirm the Supabase project and connection mode before running migrations. `manage.py migrate` changes whichever database is selected; do not run it against production as a connectivity test. Stage 2 does not transfer existing SQLite records or apply production migrations.

For an explicitly approved environment, run `.\.class\Scripts\python backend\manage.py migrate` only after verifying the configured backend and target. This applies migrations to that configured database; Stage 2 does not run it against production.

Uploaded datasets and generated CSV files are stored separately from database records under the project's `data/` directory. Moving or migrating PostgreSQL records does not move those files. Stage 3 must coordinate a database migration with a separate, verified file-storage migration; preserve the existing directory structure and do not remove files based only on database references.
Optional Celery worker (when `CELERY_TASK_ALWAYS_EAGER=false` and Redis is running):
```powershell
cd backend
..\.class\Scripts\celery -A config worker --loglevel=info
```
Swagger API documentation is available at `http://127.0.0.1:8000/api/docs/`.

### 3. Frontend (React + TypeScript)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Running Automated Tests
```powershell
# Python ML/data-science unit tests
.\.class\Scripts\pytest -v

# Django REST API, ownership, upload, and workflow tests
.\.class\Scripts\python backend\manage.py test datasets -v 2

# Frontend TypeScript & Vite production build
cd frontend && npm run build
```

## Data Protection & Limitations
- Dataset-selected direct identifiers are excluded from synthesizer training; built-in student data retains its existing `student_id` regeneration behavior.
- Dataset Explorer supports reviewed, dataset-versioned privacy roles, outlier operations, and categorical case/whitespace standardisation. Outliers are retained and category labels are unchanged unless a user chooses otherwise; the uploaded CSV remains immutable.
- Each new generation experiment snapshots privacy roles, column classifications, and preprocessing settings. Historical experiment details and PDF reports show the saved configuration, not later dataset edits.
- Exported CSVs are neutralized against CSV formula injection.
- Uploaded institutional CSVs are stored privately on disk and filtered per-user (`owner=request.user` / `created_by=request.user`).
- **Privacy disclaimer:** `NewRowSynthesis`, `DCRBaselineProtection`, `DisclosureProtection`, and nearest-neighbor DCR are empirical privacy-risk indicators, **not** formal Differential Privacy ($\epsilon, \delta$) guarantees.
- **Post-processing note:** Deterministic post-processing of derived student academic fields (`final_score`, `grade`, `academic_status`) alters joint statistics; all final evaluations are computed on the post-processed dataset.
