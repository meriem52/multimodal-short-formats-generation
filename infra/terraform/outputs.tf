output "kubeconfig_path" {
  description = "kubeconfig written by kind"
  value       = kind_cluster.this.kubeconfig_path
}

output "app_url" {
  description = "URL of the app once Argo CD has synced"
  value       = "http://shorts.localtest.me:8080"
}

output "argocd_password_cmd" {
  description = "Command to read the initial Argo CD admin password"
  value       = "kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d"
}
