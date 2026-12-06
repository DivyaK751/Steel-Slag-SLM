#!/usr/bin/env bash
# Build the chat image with Cloud Build and deploy it to Cloud Run (docs/deploy.md).
# Run from the repo root: scripts/deploy.sh
set -euo pipefail

PROJECT="${PROJECT:-lakshya-capstone}"
REGION="${REGION:-us-central1}"  # beside the LiteLLM gateway's Cloud Run service
SERVICE="${SERVICE:-steel-slag-chat}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-steel-slag-chat@${PROJECT}.iam.gserviceaccount.com}"
GATEWAY_KEY_SECRET="${GATEWAY_KEY_SECRET:-llm-gateway-key}"

# Read one setting from the environment or, failing that, from .env (never the whole file)
setting() {
  local value="${!1:-}"
  if [ -z "$value" ] && [ -f .env ]; then
    value="$(grep -E "^$1=" .env | tail -1 | cut -d= -f2- | tr -d "\"'")"
  fi
  if [ -z "$value" ]; then
    echo "Set $1 in the environment or .env" >&2
    exit 1
  fi
  printf '%s' "$value"
}

DRIVE_FOLDER_ID="$(setting DRIVE_FOLDER_ID)"
BIGQUERY_DATA_PROJECT="$(setting BIGQUERY_DATA_PROJECT)"
LLM_GATEWAY_URL="$(setting LLM_GATEWAY_URL)"

# Tag images by commit; uncommitted changes are marked so a deploy can be traced back
TAG="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain)" ]; then
  TAG="${TAG}-dirty-$(date +%Y%m%d%H%M%S)"
fi
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/steel-slag/chat:${TAG}"

echo "Building ${IMAGE}"
gcloud builds submit --project "$PROJECT" --region "$REGION" --tag "$IMAGE" .

# One instance, always on: sessions live in memory and startup loads the index (~1 min).
# No CPU throttling, so the sheets keep loading in the background after startup.
echo "Deploying ${SERVICE}"
gcloud run deploy "$SERVICE" \
  --project "$PROJECT" \
  --region "$REGION" \
  --image "$IMAGE" \
  --service-account "$SERVICE_ACCOUNT" \
  --min-instances 1 \
  --max-instances 1 \
  --concurrency 80 \
  --cpu 1 \
  --memory 2Gi \
  --no-cpu-throttling \
  --timeout 3600 \
  --allow-unauthenticated \
  --set-env-vars "GOOGLE_USE_DEFAULT_CREDENTIALS=TRUE,GOOGLE_CLOUD_PROJECT=${PROJECT},GOOGLE_CLOUD_LOCATION=global,BIGQUERY_DATA_PROJECT=${BIGQUERY_DATA_PROJECT},DRIVE_FOLDER_ID=${DRIVE_FOLDER_ID},LLM_GATEWAY_URL=${LLM_GATEWAY_URL}" \
  --set-secrets "LLM_GATEWAY_KEY=${GATEWAY_KEY_SECRET}:latest"

gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format "value(status.url)"
