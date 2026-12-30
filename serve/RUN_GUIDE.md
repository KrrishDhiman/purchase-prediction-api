# Run Guide: Real-Time Purchase Prediction Service (Steps 6 & 7)

## 1. Run All Unit, Leakage & API Tests (25 tests)
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m pytest -v
```

## 2. Run Full Local & HTTP Parity Checks
```powershell
# Full 465,207-row test set parity through ServingPredictor
.\.venv\Scripts\python.exe serve\check_parity.py --out serve\parity_local.json

# 10,000 random test rows through HTTP against a running service (max_abs_diff <= 1e-5)
.\.venv\Scripts\python.exe serve\check_parity.py --base-url http://127.0.0.1:18000 --n-http 10000 --tol 1e-5 --skip-full-local --out serve\parity_docker.json
```

## 3. Build & Run Docker Container Locally
```powershell
docker build -f serve/Dockerfile -t purchase-prediction-api:v1 .
docker run --rm -p 127.0.0.1:18000:8000 -e TORCH_NUM_THREADS=1 purchase-prediction-api:v1
```
- Base image: `python:3.12-slim` (CPU-only PyTorch `2.16.0+cpu`, non-root `appuser` uid `999`)
- Image size: `1.7GB`
- Data/secret scan: `0` data/secret files, `0` secret env vars

## 4. Run on Local Kubernetes (`kind`)
```powershell
kind create cluster --config k8s/kind-config.yaml --wait 120s
kind load docker-image purchase-prediction-api:v1 --name purchase-prediction
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --patch-file k8s/metrics-server-patch.yaml
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kubectl rollout status deployment/purchase-prediction-api --timeout=180s
```

## 5. Run Load, Autoscaling, Pod-Delete & Rollout Tests
```powershell
.\.venv\Scripts\python.exe k8s\load_test.py --base-url http://127.0.0.1:8080 --levels 2 8 20 --runs 3 --duration 10 --out k8s\load_results.json
.\.venv\Scripts\python.exe k8s\chaos_and_rollout.py
```

## 6. Clean Up Local `kind` Cluster
```powershell
kind delete cluster --name purchase-prediction
```
