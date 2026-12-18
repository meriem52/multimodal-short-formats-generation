{{- define "ssg.name" -}}{{ .Chart.Name }}{{- end -}}
{{- define "ssg.fullname" -}}{{ printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" }}{{- end -}}
{{- define "ssg.labels" -}}
app.kubernetes.io/name: {{ include "ssg.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Values.image.tag | default .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}
{{- define "ssg.selectorLabels" -}}
app.kubernetes.io/name: {{ include "ssg.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
