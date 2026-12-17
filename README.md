# ModelOps — Automated ML Deployment and Monitoring Platform

ModelOps is a local-first portfolio project for training, tracking, serving, testing, deploying, and monitoring a predictive-maintenance classifier. It runs on Windows with PowerShell and Docker Desktop; no cloud account or paid service is required.

## Architecture

```mermaid
flowchart LR
  D[UCI AI4I dataset / offline fallback] --> T[Training: 3 sklearn models]
  T --> M[MLflow tracking + versioned local artifact]
  M --> A[FastAPI model service]
  U[React + Tailwind dashboard] --> A
  A --> P[Prometheus /metrics]
  P --> G[Grafana provisioned dashboard]
  C[GitHub Actions] --> I[GHCR images]
  I --> K[Kubernetes / Minikube]
```

## Stack

Python 3.12, scikit-learn, MLflow, FastAPI, Prometheus client, React/TypeScript/Tailwind, Docker Compose, Grafana, Prometheus, Kubernetes, GitHub Actions, Trivy, and pytest.

The training code tries the public [UCI AI4I 2020 Predictive Maintenance dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) only when `ALLOW_DATA_DOWNLOAD=true`. An offline run intentionally uses sklearn's built-in breast-cancer dataset transformed into the same schema so the platform remains functional without a network connection. Metadata reports which source was actually used—no evaluation scores are hard-coded.

## Layout

```text
backend/              FastAPI app, training module, tests, container image
frontend/             React dashboard and Nginx production image
monitoring/           Prometheus scrape config and Grafana provisioning
k8s/                  Deployments, Services, HPA, ConfigMap, secret template
.github/workflows/    CI, image scan, and GHCR publishing workflow
artifacts/            Generated local model and metadata (gitignored by Docker)
```

## Quick start (Windows PowerShell)

1. Create and activate a virtual environment (recommended), then install the backend dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r backend\requirements.txt
   ```

2. Train and track the models. Use the default offline source, or set `ALLOW_DATA_DOWNLOAD=true` for AI4I.

   ```powershell
   $env:PYTHONPATH = "backend"
   python -m scripts.train
   ```

3. Start the API in one terminal:

   ```powershell
   $env:PYTHONPATH = "backend"
   uvicorn app.main:app --reload --app-dir backend
   ```

4. In another terminal, start the dashboard:

   ```powershell
   Set-Location frontend
   npm install
   npm run dev
   ```

Open the dashboard URL Vite prints (normally `http://localhost:5173`), API documentation at `http://localhost:8000/docs`, and metrics at `http://localhost:8000/metrics`.

## Docker deployment

Start Docker Desktop first, copy `.env.example` to `.env` if you want a different local Grafana password, then run:

```powershell
docker compose up --build
```

Services: dashboard `http://localhost:8080`, API docs `http://localhost:8000/docs`, MLflow `http://localhost:5000`, Prometheus `http://localhost:9090`, and Grafana `http://localhost:3000`. The Grafana dashboard and Prometheus data source are provisioned automatically. To record a training run in the Compose MLflow service:

```powershell
docker compose exec backend python -m scripts.train
```

The first API start creates a model artifact if absent. Compose volumes retain artifacts, MLflow storage, Prometheus, and Grafana state. Stop with `docker compose down`; add `-v` only when deliberately removing all local persisted data.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/predictions` | Validated single prediction |
| `POST` | `/api/v1/predictions/batch` | CSV upload, max 1,000 rows |
| `GET` | `/api/v1/model` | Current model identity and features |
| `GET` | `/api/v1/model/versions` | Locally recorded artifact versions |
| `GET` | `/api/v1/model/evaluation` | Actual held-out metrics and confusion matrix |
| `GET` | `/api/v1/predictions/history` | Current-process prediction history |
| `GET` | `/api/v1/telemetry` | Current-process latency/status observations |
| `GET` | `/healthz`, `/readyz`, `/metrics` | Health, model readiness, Prometheus metrics |

Use [sample-batch.csv](sample-batch.csv) with the batch endpoint. Required CSV columns are `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`, `torque_nm`, `tool_wear_min`, and `product_type` (`L`, `M`, or `H`).

## Testing and quality checks

```powershell
$env:PYTHONPATH = "backend"
python -m pytest backend\tests -q
python -m ruff check backend\app backend\scripts backend\tests
Set-Location frontend; npm install; npm run lint; npm run build
kubectl kustomize ..\k8s
```

Tests cover offline training/inference, single and batch requests, invalid input, health/readiness, model endpoints, and Prometheus metrics.

## Kubernetes / Minikube

Install Minikube separately (it was deliberately not made a project dependency), start Docker Desktop, and run:

```powershell
minikube start --driver=docker
minikube image load modelops-backend:local
minikube image load modelops-frontend:local
# Change ghcr.io/YOUR_ORG image references in k8s/backend.yaml and k8s/frontend.yaml
# to modelops-backend:local and modelops-frontend:local for this local image route.
kubectl apply -k k8s
kubectl -n modelops rollout status deployment/modelops-backend
minikube service -n modelops modelops-frontend --url
```

For a remote GHCR deployment, replace `YOUR_ORG` with the GitHub owner and use a published version tag. The HPA needs Metrics Server (normally enabled by Minikube): `minikube addons enable metrics-server`. Roll back a bad release with:

```powershell
kubectl -n modelops rollout undo deployment/modelops-backend
kubectl -n modelops rollout undo deployment/modelops-frontend
```

The Kubernetes manifests deliberately do not deploy the local Compose observability stack; use a cluster Prometheus/Grafana installation and scrape the backend `/metrics` service in a production-like cluster.

## CI/CD

`ci.yml` runs Python lint/tests, React lint/build, and client-side Kustomize rendering. `publish.yml` only runs for version tags (`v*`), builds both images, scans them with Trivy (failing on fixable HIGH/CRITICAL), and publishes versioned tags to GHCR. It validates manifests but never assumes a GitHub-hosted runner can reach your local Minikube cluster.

## Monitoring

Prometheus exports request totals by method/path/status, request-duration histograms, prediction counts by outcome, a model-version info gauge, and readiness. Grafana’s provisioned dashboard uses these for request rate, p95 latency, 5xx ratio, prediction count, and availability. Container CPU/memory data requires the usual Prometheus container/node exporter or Kubernetes metrics integration; it is intentionally not fabricated by the application.

## Troubleshooting

- **Docker pipe error:** launch Docker Desktop and wait for its engine to be running before `docker compose up`.
- **First startup is slow:** training runs once to create an artifact; later starts load the persisted artifact.
- **AI4I data is not downloaded:** expected by default. Set `ALLOW_DATA_DOWNLOAD=true` before the training command when internet access is available.
- **Dashboard says unavailable:** confirm `http://localhost:8000/readyz` returns `ready`; the Vite proxy expects the backend at port 8000.
- **HPA shows unknown metrics:** enable the Minikube Metrics Server addon and wait a minute.
- **Grafana login fails:** check the `GRAFANA_ADMIN_PASSWORD` in `.env`; existing Grafana volume state keeps the original password.

## Verified Project Results

### Machine Learning

Dataset: UCI AI4I 2020 Predictive Maintenance
Selected model: Random Forest
Training strategy: Stratified 80/20 split with class balancing

| Metric | Result |
|---|---:|
| Accuracy | 97.95% |
| Precision | 71.43% |
| Recall | 66.18% |
| F1 Score | 68.70% |
| PR-AUC | 75.69% |
| ROC-AUC | 96.24% |

### Model Comparison

| Algorithm | F1 Score |
|---|---:|
| Logistic Regression | 24.19% |
| Random Forest | 68.70% |
| Gradient Boosting | 47.39% |

### DevOps and MLOps Validation

- Automated model training and versioned artifact packaging.
- MLflow experiment tracking and model comparison.
- Containerized FastAPI backend and React frontend.
- Kubernetes deployment with two backend and two frontend replicas.
- Horizontal Pod Autoscaler validated from two to five replicas under synthetic CPU load.
- Automatic pod recovery after manual pod deletion.
- Rolling deployments and deployment rollback verified.
- Consistent model versions across backend replicas.
- Prometheus metrics and Grafana monitoring through Docker Compose.
- Seven automated backend tests passed.
- Frontend production build verified.
- Container security remediation reduced 91 fixable HIGH and CRITICAL findings to zero across both application images.
- GitHub Actions configured for automated testing, model training, image building, security scanning and GHCR publication.

### Automated Release Build

The release Dockerfile trains on the official AI4I dataset and packages
the selected model into the backend image. Dataset download failures
block the release instead of silently using fallback data.

The publishing workflow scans each image before publishing that exact
image to GitHub Container Registry.

### Limitations

- Prediction history is stored in process memory.
- Kubernetes deployment is local rather than cloud-hosted.
- Autoscaling was validated using synthetic CPU load.
- Monitoring services run through Docker Compose.
- Python dependencies are not fully version-pinned.
- GitHub-hosted workflow execution is pending initial publication.
- The offline fallback dataset is intended only for development testing.


