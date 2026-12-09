# Handover: running the pipeline on your own accounts

Every account the pipeline uses is set in GitHub, under **Settings → Secrets and variables →
Actions**. No workflow names a person or a project. To move the pipeline to new accounts,
change the values below and copy the data once (last section).

## What runs, and on what

| Part | Runs on | Uses |
|---|---|---|
| Nightly paper chain (**Fetch papers**, 00:15 UTC) | GitHub's Linux machines | OpenAlex, Drive, BigQuery, Gemini on Vertex AI, Cloud Run |
| Chat | Cloud Run | BigQuery, Drive, the LiteLLM gateway ([docs/chat.md](chat.md)) |
| Chat deploys (**Deploy chat**, on every push to `main`) | GitHub's Linux machines | Cloud Build, Cloud Run |

## Secrets

| Secret | Holds | Used by |
|---|---|---|
| `OPENALEX_API_KEY_<NAME>` | one OpenAlex key per name in `OPENALEX_KEY_NAMES` | fetching papers |
| `OPENALEX_CONTACT_EMAIL` | a contact email for OpenAlex and publishers | fetching papers |
| `DRIVE_FOLDER_ID` | ID of the Drive folder holding the papers | every pipeline step |
| `GOOGLE_OAUTH_TOKEN_JSON` | a saved Drive login ([docs/paper_fetcher_setup.md](paper_fetcher_setup.md), step 3) | every pipeline step |
| `GOOGLE_CLOUD_PROJECT` | the main Google Cloud project: BigQuery and Gemini | every pipeline step |
| `GCP_SERVICE_ACCOUNT_JSON` | key of a service account in that project | every pipeline step |
| `GOOGLE_CLOUD_PROJECT_<NAME>`, `GCP_SERVICE_ACCOUNT_JSON_<NAME>` | only with `DESCRIBE_BILLED_TO`: the project and key that pay for table descriptions | describing tables |

The service account in `GCP_SERVICE_ACCOUNT_JSON` needs, in the main project, **BigQuery Job
User** and **Vertex AI User**, and **BigQuery Data Editor** on both datasets, `steel_slag` and
`steel_slag_extraction`.

The Drive login in `GOOGLE_OAUTH_TOKEN_JSON` owns the files the pipeline writes. Build the
search index only through GitHub (**Build search index**), so every index file has that one
owner and each build can delete the previous one.

## Variables

| Variable | Example | Meaning | Left empty |
|---|---|---|---|
| `OPENALEX_KEY_NAMES` | `["MAIN","BACKUP"]` | the OpenAlex keys, in the order the fetch uses them | the nightly run stops |
| `PAPERS_PER_NIGHT` | `10` | papers parsed and extracted into the chat each night | 10 |
| `GEMINI_USD_CAP` | `100` | estimated Gemini spend at which table describing stops, per run | 100 |
| `DESCRIBE_BILLED_TO` | `KANE` | the `<NAME>` whose project pays for table descriptions | the main project pays |
| `CHAT_PROJECT` | `my-chat-project` | Google Cloud project the chat runs in | refresh and deploy stop |
| `CHAT_REFRESH` | `off` | `off` stops the nightly run from restarting the chat with the new papers | the chat restarts each night |
| `CHAT_REGION` | `us-central1` | Cloud Run region | `us-central1` |
| `CHAT_SERVICE` | `steel-slag-chat` | Cloud Run service name | `steel-slag-chat` |
| `WIF_PROVIDER` | `projects/123456789/locations/global/workloadIdentityPools/github/providers/steel-slag-slm` | the provider GitHub signs in through | refresh and deploy stop |
| `DEPLOYER_SERVICE_ACCOUNT` | `github-deployer@my-chat-project.iam.gserviceaccount.com` | the account GitHub acts as on Cloud Run | refresh and deploy stop |

[docs/deploy.md](deploy.md) creates the deployer account and the provider. Its commands use
`P` for the chat project, `PN` for its number and `REPO` for the GitHub repository.

Search terms, title filters, Gemini models and prompts are in
[configs/base.yaml](../configs/base.yaml) and [prompts/](../prompts/).

## Moving to new accounts

1. **Drive.** Copy or transfer the papers folder, with its `Rejected`, parsed and search index
   subfolders, into a folder the new Drive login owns. Set `DRIVE_FOLDER_ID` and
   `GOOGLE_OAUTH_TOKEN_JSON`.
2. **BigQuery.** Copy the datasets `steel_slag` and `steel_slag_extraction` into the new main
   project, e.g. `bq cp old-project:steel_slag.papers new-project:steel_slag.papers` for each
   table. Set `GOOGLE_CLOUD_PROJECT` and `GCP_SERVICE_ACCOUNT_JSON`.
3. **Chat.** In the chat project, follow [docs/deploy.md](deploy.md): the service account, the
   gateway key secret, the deployer and the provider. Set `CHAT_PROJECT` and the gateway
   settings in `.env`, run `scripts/deploy.sh` once, then set the chat variables above.
4. **OpenAlex.** Add one `OPENALEX_API_KEY_<NAME>` secret per key and list the names in
   `OPENALEX_KEY_NAMES`.
5. **Check.** Run **Fetch papers** by hand from `main` with max papers `1` and papers to chat
   `1`. Every job turns green, and the chat's sources page shows the new paper count.
