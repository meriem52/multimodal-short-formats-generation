# DevOps & Deployment

This document describes how the **Smart Short Generator** web app (Gradio UI in
`scripts/interface.py`) is packaged, tested, shipped and run.

## Architecture

```
 developer ──push──▶ GitHub ──▶ GitHub Actions
                                  ├─ CI: ruff · pytest · hadolint · helm lint + kubeconform · terraform validate
                                  └─ Release: buildx (amd64/arm64) ─▶ GHCR
                                              ├─ SBOM + SLSA provenance
                                              ├─ Trivy scan ─▶ GitHub Security tab
                                              └─ cosign keyless signature
                                                        │
 Terraform ─▶ kind cluster ─▶ ingress-nginx + Argo CD ◀─┘ (GitOps: watches deploy/helm on main)
                                         │
                                         ▼
                   Helm release: Deployment (non-root, read-only FS, probes)
                                 Service · Ingress · HPA · PDB · ServiceMonitor
                                         │
                            Prometheus ─▶ Grafana dashboard
```

## Technologies

| Layer | Tooling |
|---|---|
| App runtime | FastAPI + Uvicorn serving Gradio 6, `/healthz`, `/readyz`, `/metrics` |
| Packaging | Multi-stage Dockerfile, `uv` for dependency install, non-root user, `tini`, HEALTHCHECK |
| CI | GitHub Actions: Ruff, Pytest, Hadolint, Helm lint, kubeconform, Terraform validate |
| CD / supply chain | Docker Buildx multi-arch, GHCR, SBOM, SLSA provenance, Trivy, Sigstore cosign, artifact attestations |
| Orchestration | Kubernetes + Helm chart (HPA, PDB, probes, hardened securityContext) |
| GitOps | Argo CD Application (auto-sync, prune, self-heal) |
| IaC | Terraform: kind cluster, ingress-nginx, Argo CD, app registration |
| Observability | Prometheus metrics, Prometheus + Grafana (provisioned dashboard) |
| Maintenance | Dependabot for pip, Docker, Actions, Terraform |

## Run it

### 1. Locally (Python)

```bash
make install
make test
make run                     # http://localhost:7860
```

### 2. Docker Compose (app + monitoring)

```bash
docker compose up --build -d
# App        http://localhost:7860
# Prometheus http://localhost:9090
# Grafana    http://localhost:3000  (dashboard "Smart Short Generator")
```

### 3. Kubernetes with Helm

```bash
helm upgrade --install shorts deploy/helm/smart-short-generator \
  -n shorts --create-namespace \
  --set image.tag=main \
  --set ingress.enabled=true --set ingress.host=shorts.example.com
```

### 4. Full platform as code (Terraform + Argo CD)

Requires Docker, Terraform >= 1.6 and kubectl.

```bash
make tf-up
# Argo CD syncs deploy/helm/smart-short-generator from main.
# App: http://shorts.localtest.me:8080
make tf-down
```

## Release

Every push to `main` publishes `ghcr.io/meriem52/multimodal-short-formats-generation:main`
and `:sha-<short>`. A `vX.Y.Z` tag also publishes `:X.Y.Z`. Verify a signature with:

```bash
cosign verify ghcr.io/meriem52/multimodal-short-formats-generation:main \
  --certificate-identity-regexp 'https://github.com/meriem52/multimodal-short-formats-generation/.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## Scope

The container serves the web interface. The research pipeline (ImageBind
embeddings, Whisper, geometric and semantic filtering) stays in the notebooks
and needs a GPU; it is not part of the image.
