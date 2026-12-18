variable "cluster_name" {
  description = "Name of the local Kubernetes (kind) cluster"
  type        = string
  default     = "shorts"
}

variable "argocd_chart_version" {
  description = "Version of the argo-cd Helm chart"
  type        = string
  default     = "8.3.0"
}

variable "ingress_nginx_chart_version" {
  description = "Version of the ingress-nginx Helm chart"
  type        = string
  default     = "4.13.0"
}

variable "app_repo_url" {
  description = "Git repository watched by Argo CD"
  type        = string
  default     = "https://github.com/meriem52/multimodal-short-formats-generation.git"
}
