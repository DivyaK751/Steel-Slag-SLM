#!/usr/bin/env bash
# Build the chat image with Cloud Build and deploy it to Cloud Run (docs/deploy.md).
# Usage: scripts/deploy.sh [--image-only]   (from any folder)
#   --image-only: roll out new code and keep the service's settings (what CI runs on main)
set -euo pipefail
cd "$(dirname "$0")/.."  # .env and the build context are both at the repo root

# Read one setting from the environment or, failing that, from .env (never the whole file)
setting() {
  local value="${!1:-}"
  if [ -z "$value" ] && [ -f .env ]; then
    # Drop a trailing " # comment", surrounding spaces and quotes
    value="$(grep -E "^$1=" .env | tail -1 | cut -d= -f2- | sed -E 's/[[:space:]]+#.*$//; s/^[[:space:]]+|[[:space:]]+$//g' | tr -d "\"'")"
  fi
  if [ -z "$value" ]; then
    echo "Set $1 in the environment or .env" >&2
    exit 1
  fi
  printf '%s' "$value"
}

# The chat's own Google Cloud project: PROJECT (CI sets it), else CHAT_PROJECT in .env
PROJECT="${PROJECT:-$(setting CHAT_PROJECT)}"
REGION="${REGION:-us-central1}"  # beside the LiteLLM gateway's Cloud Run service
SERVICE="${SERVICE:-steel-slag-chat}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-steel-slag-chat@${PROJECT}.iam.gserviceaccount.com}"
GATEWAY_KEY_SECRET="${GATEWAY_KEY_SECRET:-llm-gateway-key}"

IMAGE_ONLY=false
[ "${1:-}" = "--image-only" ] && IMAGE_ONLY=true

# Read the settings before the slow build, so a missing one stops the script straight away
if ! $IMAGE_ONLY; then
  DRIVE_FOLDER_ID="$(setting DRIVE_FOLDER_ID)"
  BIGQUERY_DATA_PROJECT="$(setting BIGQUERY_DATA_PROJECT)"
  LLM_GATEWAY_URL="$(setting LLM_GATEWAY_URL)"
  # The papers registry sits in the data project; without this the chat would look in $PROJECT
  BIGQUERY_PAPERS_TABLE="$(setting BIGQUERY_PAPERS_TABLE)"
fi

# Tag images by commit; uncommitted changes are marked so a deploy can be traced back
TAG="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain)" ]; then
  TAG="${TAG}-dirty-$(date +%Y%m%d%H%M%S)"
fi
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/steel-slag/chat:${TAG}"

echo "Building ${IMAGE}"
gcloud builds submit --project "$PROJECT" --region "$REGION" --tag "$IMAGE" .

echo "Deploying ${SERVICE}"
if $IMAGE_ONLY; then
  # Env vars, secrets, scaling and access all carry over from the current revision
  gcloud run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" --image "$IMAGE"
else
  # One instance, always on: sessions live in memory and startup loads the index (~1 min).
  # No CPU throttling, so the sheets keep loading in the background after startup.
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
    --set-env-vars "GOOGLE_USE_DEFAULT_CREDENTIALS=TRUE,GOOGLE_CLOUD_PROJECT=${PROJECT},GOOGLE_CLOUD_LOCATION=global,BIGQUERY_DATA_PROJECT=${BIGQUERY_DATA_PROJECT},DRIVE_FOLDER_ID=${DRIVE_FOLDER_ID},BIGQUERY_PAPERS_TABLE=${BIGQUERY_PAPERS_TABLE},LLM_GATEWAY_URL=${LLM_GATEWAY_URL}" \
    --set-secrets "LLM_GATEWAY_KEY=${GATEWAY_KEY_SECRET}:latest"
fi

gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format "value(status.url)"
