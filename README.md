# multimodal-short-formats-generation

## TUNISIAN REPUBLIC  
**Ministry of Higher Education and Scientific Research**  
**University of Carthage**  
**National Institute of Applied Sciences and Technology**

---

##  Project Overview
This project is a professional personal project / end-of-year project entitled:  
**"Intelligent Multimodal Approach for Automatic Generation of High-Impact Short Formats (Shorts / Reels)"**



---

##  Students Involved
- Ben Amor Hanine  
- Cheriaa Nermine  
- Bhar Amira  

##  Contributor (this repository)
- Logtari Mariem

##  Supervisor
- Mme Mliki Hazar  

---

##  Level
RT4  

## Academic Year
2025 / 2026

## Drive Link
https://drive.google.com/drive/folders/1USZ-7yEKhFQA0LXExncOa0O7Fe7BpbCv?usp=drive_link

---

## DevOps & Deployment

[![CI](https://github.com/meriem52/multimodal-short-formats-generation/actions/workflows/ci.yml/badge.svg)](https://github.com/meriem52/multimodal-short-formats-generation/actions/workflows/ci.yml)
[![Release](https://github.com/meriem52/multimodal-short-formats-generation/actions/workflows/release.yml/badge.svg)](https://github.com/meriem52/multimodal-short-formats-generation/actions/workflows/release.yml)

The web interface is containerised and deployable on Kubernetes through a GitOps workflow.

- **Container**: multi-stage Docker image built with `uv`, non-root, health-checked
- **CI/CD**: GitHub Actions (Ruff, Pytest, Hadolint, Helm lint, kubeconform, Terraform validate), multi-arch build pushed to GHCR
- **Supply chain**: SBOM, SLSA provenance, Trivy scan, cosign keyless signing
- **Kubernetes**: Helm chart with HPA, PDB, probes and a hardened security context
- **GitOps / IaC**: Argo CD + Terraform (kind, ingress-nginx, Argo CD)
- **Observability**: `/metrics` for Prometheus, Grafana dashboard

Quick start:

```bash
docker compose up --build -d   # app on :7860, Prometheus :9090, Grafana :3000
```

Full guide: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
