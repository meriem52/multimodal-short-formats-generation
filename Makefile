IMAGE ?= ghcr.io/meriem52/multimodal-short-formats-generation
TAG   ?= local

.PHONY: install lint test run docker-build up down helm-lint tf-up tf-down

install:      ## Install app + dev dependencies
	uv venv && uv pip install -r requirements/dev.txt

lint:         ## Ruff lint
	uv run --no-sync ruff check .

test:         ## Unit tests
	GRADIO_ANALYTICS_ENABLED=False uv run --no-sync pytest -q tests

run:          ## Run the app locally on :7860
	uv run --no-sync uvicorn app.main:app --reload --port 7860

docker-build: ## Build the container image
	docker build --build-arg APP_VERSION=$(TAG) -t $(IMAGE):$(TAG) .

up:           ## App + Prometheus + Grafana
	docker compose up --build -d

down:
	docker compose down

helm-lint:
	helm lint deploy/helm/smart-short-generator

tf-up:        ## kind cluster + ingress + Argo CD (GitOps deploy)
	cd infra/terraform && terraform init && terraform apply

tf-down:
	cd infra/terraform && terraform destroy
