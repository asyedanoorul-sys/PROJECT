# Retail Product Image Classifier — End-to-End MLOps Project

An end-to-end deep learning project that classifies retail product photos into
10 categories and serves the model through a production-style pipeline:
**training → experiment tracking → API → Docker → CI/CD → Kubernetes.**

- **Domain:** Computer Vision / Recommendation Systems (e-commerce)
- **Task:** Classify a product image into one of 10 categories
- **Dataset:** Fashion-MNIST (70,000 grayscale 28×28 images, auto-downloads)
- **Framework:** PyTorch + FastAPI + MLflow + Docker + GitHub Actions + Minikube

---

## 1. Problem statement & justification

| Item | Description |
|---|---|
| **Problem statement** | Online retailers receive thousands of product images that must be sorted into catalog categories. Manual tagging is slow and inconsistent. |
| **Real-world significance** | Automatic categorization powers search, filtering, and recommendation systems; it reduces catalog-management cost and improves the shopping experience. |
| **Dataset source** | Fashion-MNIST (Zalando Research), fetched via `torchvision.datasets.FashionMNIST` — downloads automatically on first run into `data/`. |
| **Expected outcomes** | A trained classifier with ≥ 90% test accuracy, served as an API and deployed to Kubernetes, with a measurable improvement from Model v1 to v2. |

**Classes:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

---

## 2. Development environment (Linux)

Developed and run on **Ubuntu 22.04 LTS**. Recommended setup:

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Package management
pip install --upgrade pip
pip install -r requirements.txt
```

Useful Linux terminal topics demonstrated across this project: virtual
environments (`venv`), package management (`pip`), file permissions
(`chmod +x`), and process management (`docker`, `kubectl`, background `mlflow ui`).

---

## 3. Project structure

```
final-project/
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .github/workflows/ci-cd.yml     # CI/CD pipeline (GitHub Actions)
├── src/
│   ├── model.py                    # BaselineCNN (v1) + ImprovedCNN (v2)
│   ├── data.py                     # Fashion-MNIST loaders (+augmentation)
│   └── utils.py                    # seeding, train/eval loops, metrics
├── training/
│   ├── train.py                    # trains a version + logs to MLflow
│   └── compare.py                  # v1 vs v2 comparison report
├── deployment/
│   ├── app.py                      # FastAPI: / , /health , /predict
│   └── schema.py                   # request/response models
├── kubernetes/
│   ├── deployment.yaml
│   └── service.yaml
├── tests/
│   └── test_api.py                 # API smoke tests (run in CI)
├── models/                         # trained weights (.pt) land here
└── data/                           # dataset auto-downloads here
```

---

## 4. Deep learning model development (v1 & v2)

Two model versions are trained and compared.

| | **Version 1 — Baseline** | **Version 2 — Improved** |
|---|---|---|
| Architecture | 2 conv blocks, plain | 4 conv blocks + BatchNorm |
| Regularization | none | BatchNorm + Dropout(0.3) |
| Data augmentation | no | yes (flip, rotate, translate) |
| Params | ~207k | ~872k |

```bash
# Train the baseline
python training/train.py --version v1 --epochs 5

# Train the improved model (with augmentation)
python training/train.py --version v2 --epochs 8 --augment

# Generate the comparison report (reports/model_comparison.md)
python training/compare.py
```

**Deliverables:** training code (`training/train.py`), evaluation metrics
(logged to MLflow: accuracy, macro-F1, loss), and the comparison report
(`reports/model_comparison.md`).

---

## 5. Experiment tracking (MLflow)

Every run logs **parameters, metrics, training runs, model versions, and
artifacts**, and registers the model in the MLflow Model Registry.

```bash
# After training, launch the MLflow UI
mlflow ui        # open http://127.0.0.1:5000
```

In the UI you can view the `retail-product-classifier` experiment, compare the
v1 and v2 runs side by side, and see the registered model.

**Screenshots to capture:** experiment runs list, run comparison view,
registered model page.

---

## 6. Model serving (FastAPI)

The trained model is served as a REST API.

```bash
uvicorn deployment.app:app --host 0.0.0.0 --port 8000
# Interactive docs: http://localhost:8000/docs
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Service info, model version, available classes |
| `/health` | GET | Liveness/readiness — reports `model_loaded` |
| `/predict` | POST | Upload an image file; returns predicted class + confidence |

Example prediction:

```bash
curl -X POST http://localhost:8000/predict \
     -F "file=@sample.png"
# {"predicted_class":"Sneaker","predicted_index":7,"confidence":0.982,...}
```

The API version is set via `MODEL_VERSION` (default `v2`) and `MODEL_PATH`.

---

## 7. Containerization (Docker)

> Train at least the v2 model first so `models/model_v2.pt` exists — the image
> copies it in.

```bash
docker build -t final-project:v1 .
docker run -p 8000:8000 final-project:v1
# then hit http://localhost:8000/health
```

**Required files:** `Dockerfile`, `requirements.txt`.
**Deliverables:** built image, running container, build screenshots.

---

## 8. Version control (Git & GitHub)

```bash
git init
git add .
git commit -m "Initial commit: end-to-end MLOps project"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

The repository contains `README.md`, `src/`, `data/`, `training/`,
`deployment/`, `kubernetes/`, `requirements.txt`, and `Dockerfile`.

---

## 9. CI/CD pipeline (GitHub Actions)

`.github/workflows/ci-cd.yml` runs on every push/PR to `main`:

1. **CI (`test` job):** installs dependencies and runs the pytest API smoke
   tests (they pass without trained weights via an untrained-model fallback).
2. **CD (`docker` job):** builds the Docker image and, if `DOCKERHUB_USERNAME`
   / `DOCKERHUB_TOKEN` repository secrets are set, pushes it to Docker Hub.

Run the tests locally the same way CI does:

```bash
pytest -q
```

**Deliverables:** the workflow file and a screenshot of a successful pipeline run.

---

## 10. Kubernetes deployment (Minikube)

```bash
minikube start

# Build the image inside Minikube's Docker so no registry is needed
eval $(minikube docker-env)
docker build -t final-project:v1 .

kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml

kubectl get pods
kubectl get services

# Open the service in a browser
minikube service retail-classifier-service
```

`deployment.yaml` runs 2 replicas with readiness/liveness probes on `/health`;
`service.yaml` exposes them via a NodePort.

**Deliverables:** running pods, running services, deployment screenshots.

---

## Quick start (full pipeline)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python training/train.py --version v1 --epochs 5
python training/train.py --version v2 --epochs 8 --augment
python training/compare.py
mlflow ui &                       # view experiments

uvicorn deployment.app:app --port 8000   # serve locally
pytest -q                                 # run tests

docker build -t final-project:v1 . && docker run -p 8000:8000 final-project:v1

minikube start
eval $(minikube docker-env) && docker build -t final-project:v1 .
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
```

---

## Submission checklist

**Demonstration video (5–10 min):** project overview → dataset → model
architecture & training → MLflow tracking → API demo → Docker run → GitHub repo
→ CI/CD run → Minikube deployment → live prediction.

**Screenshots:** MLflow runs, MLflow run comparison, registered model, GitHub
repo structure, GitHub Actions run, `docker build` + running container, API
prediction result, `kubectl get deployments`, `kubectl get pods`,
`kubectl get services`.
