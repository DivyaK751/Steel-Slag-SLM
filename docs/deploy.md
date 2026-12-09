# Deploy the chat

The chat runs on Cloud Run as one container. The API (`backend/`) also serves the built UI
(`frontend/dist`), so the browser talks to a single origin, just as with the Vite proxy in
development. The image is built from the `Dockerfile` in the repo root.

| | |
|---|---|
| Project | `lakshya-capstone`: the service runs and is billed here, beside the LiteLLM gateway |
| Region | `us-central1` |
| Service | `steel-slag-chat`, running as `steel-slag-chat@lakshya-capstone.iam.gserviceaccount.com` |
| Data | BigQuery datasets `steel_slag` and `steel_slag_extraction` in `capstone-project-511200`, plus the team Drive folder |

GitHub reads the project, region, service and sign-in from repository variables
(`CHAT_PROJECT`, `CHAT_REGION`, `CHAT_SERVICE`, `WIF_PROVIDER`, `DEPLOYER_SERVICE_ACCOUNT`;
[docs/handover.md](handover.md)). `scripts/deploy.sh` reads `CHAT_PROJECT` from `.env`.

## Deploy a new version

```bash
gcloud auth login            # once per machine
scripts/deploy.sh            # builds with Cloud Build (no local Docker needed), then deploys
```

The script prints the service URL. It reads `DRIVE_FOLDER_ID`, `BIGQUERY_DATA_PROJECT`,
`BIGQUERY_PAPERS_TABLE` and `LLM_GATEWAY_URL` from your environment or `.env`. The gateway key never leaves Secret
Manager. Images are tagged with the commit; uncommitted changes add `-dirty-<time>` to the tag.

A new version starts while the old one keeps serving. It takes about a minute to load the
search index from Drive, and Cloud Run switches traffic once it listens.

```bash
gcloud run services logs tail steel-slag-chat --project lakshya-capstone --region us-central1
```

## Automatic deploys (GitHub Actions)

`.github/workflows/deploy_chat.yml` runs on every push to `main` that touches the chat's code
(`src/`, `backend/`, `frontend/`, `configs/`, `prompts/`, the lockfile or the build files). It
can also be started by hand from the Actions tab.

1. **test:** the Python tests and the frontend's lint, tests and build. A failure stops the
   rollout. The test files for the PDF and indexing tools are skipped, because they need the
   several-GB indexing group, which the image does not include.
2. **deploy:** `scripts/deploy.sh --image-only`. It builds the image and rolls it out, keeping
   the service's env vars, secrets, scaling and public access as they are.

Settings change only when someone runs `scripts/deploy.sh` (without `--image-only`) by hand. That
is also the way to deploy a branch before it merges.

GitHub signs in to Google Cloud with Workload Identity Federation, so it stores no key. Only
pushes to `main` of `DivyaK751/Steel-Slag-SLM` can sign in, and they act as
`github-deployer@lakshya-capstone.iam.gserviceaccount.com`, which can build and roll out but
read no data.

## Why one instance

Chat sessions (the last question's form, the slag profile) live in the server's memory
(`backend/sessions.py`), capped at the 10,000 most recently used. A second instance would not
see them, so the service runs
**exactly one instance with one uvicorn worker**: `--min-instances 1 --max-instances 1`.
One instance serves many people at once (up to 80 concurrent requests), and each answer streams
in its own thread. To run more instances, move sessions to a shared store first.

`--min-instances 1` keeps it warm, so nobody waits through the one-minute startup.
`--no-cpu-throttling` lets the extraction sheets finish loading in the background after startup.
`--timeout 3600` keeps long answer streams open.

## Sign-in to Google

The deployed API signs in as its service account, with no key file:
`GOOGLE_USE_DEFAULT_CREDENTIALS=TRUE` makes Drive use the identity Cloud Run provides, and
BigQuery uses it by default. Locally nothing changes: leave the flag unset and keep your
`GOOGLE_OAUTH_CLIENT_FILE` login.

## One-time setup

In `lakshya-capstone` (needs Owner, or the matching admin roles):

```bash
P=lakshya-capstone
SA=steel-slag-chat@$P.iam.gserviceaccount.com

gcloud services enable cloudbuild.googleapis.com --project $P
gcloud artifacts repositories create steel-slag --repository-format=docker \
  --location=us-central1 --project $P

gcloud iam service-accounts create steel-slag-chat --display-name="Steel slag chat" --project $P
gcloud projects add-iam-policy-binding $P --member="serviceAccount:$SA" \
  --role=roles/bigquery.jobUser          # queries run and are billed in this project

printf '%s' "<the LiteLLM key>" | gcloud secrets create llm-gateway-key --data-file=- --project $P
gcloud secrets add-iam-policy-binding llm-gateway-key --project $P \
  --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor
```

For the automatic deploys (GitHub Actions), also in `lakshya-capstone`:

```bash
P=lakshya-capstone; PN=168975889494; REPO=DivyaK751/Steel-Slag-SLM
DEPLOYER=github-deployer@$P.iam.gserviceaccount.com

gcloud services enable iamcredentials.googleapis.com sts.googleapis.com --project $P
gcloud iam service-accounts create github-deployer --display-name="GitHub deploys" --project $P
for role in roles/run.developer roles/cloudbuild.builds.editor roles/viewer \
    roles/serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding $P --member="serviceAccount:$DEPLOYER" --role=$role
done
gcloud storage buckets add-iam-policy-binding gs://${P}_cloudbuild \
  --member="serviceAccount:$DEPLOYER" --role=roles/storage.admin   # uploads the build source
gcloud storage buckets add-iam-policy-binding gs://$PN-us-central1-cloudbuild-logs \
  --member="serviceAccount:$DEPLOYER" --role=roles/storage.objectViewer   # streams build logs
for sa in steel-slag-chat@$P.iam.gserviceaccount.com $PN-compute@developer.gserviceaccount.com; do
  gcloud iam service-accounts add-iam-policy-binding $sa --project $P \
    --member="serviceAccount:$DEPLOYER" --role=roles/iam.serviceAccountUser
done

gcloud iam workload-identity-pools create github --location=global --project $P
gcloud iam workload-identity-pools providers create-oidc steel-slag-slm \
  --location=global --workload-identity-pool=github --project $P \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref \
  --attribute-condition="assertion.repository=='$REPO' && assertion.ref=='refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding $DEPLOYER --project $P \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PN/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"
```

Also needed:
- **Drive:** share the team Drive folder (`DRIVE_FOLDER_ID`) with the service account's email
  as **Viewer**. That is enough while the search index's folders exist. At startup the chat
  creates them if they are missing, which needs **Editor**, so a renamed or missing index
  folder makes the service fail to start with a 403 in its logs.
- **BigQuery data:** the owner of `capstone-project-511200` adds the service account as
  **Reader** on the datasets `steel_slag` and `steel_slag_extraction` (BigQuery console →
  dataset → Sharing → Permissions).

## Check it

1. Open the URL. "Starting the assistant…" shows only during startup.
2. Ask a question. The answer should stream word by word, not arrive all at once.
3. Ask a follow-up ("and for BOF?") and check that it builds on the last answer.
4. In the Cloud Run metrics, memory should stay under the 2 GiB limit; raise `--memory` in
   `scripts/deploy.sh` if it doesn't.

## Run the image locally

```bash
docker build -t steel-slag-chat .
docker run --rm -p 8765:8080 --env-file .env \
  -v ~/.config/steel_slag_slm:/root/.config/steel_slag_slm \
  -v ~/.config/gcloud:/root/.config/gcloud:ro \
  -e GOOGLE_OAUTH_CLIENT_FILE= -e GCP_CREDENTIALS_FILE= steel-slag-chat
```

Then open http://localhost:8765. The container reuses your saved Drive login and your gcloud login
(for BigQuery) instead of the service account. Paths in `.env` point at your Mac, so the two
`-e` flags blank the ones that would not exist inside the container. The Drive login folder is
mounted writable because a refreshed login is saved back to it.
