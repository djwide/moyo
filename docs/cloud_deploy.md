# Cloud worker deploy (job + worker pool)

One Cloud Build config builds the container and rolls out both runtimes.

## Deploy from your machine

```bash
cd moyo
gcloud builds submit --config=cloudbuild.yaml --project=senteguard-website
```

The build pushes `us-central1-docker.pkg.dev/senteguard-website/moyo/worker:${BUILD_ID}`,
updates job `moyo-report-worker-no-vpc`, and updates worker pool
`moyo-interactive-worker` (`python pool_worker.py`).

Moyo Scan orders from admin, the site, and the API launch as Cloud Run job
`moyo-report-worker-no-vpc`. The worker pool runs MoyoMap pipeline orders.
If a leftover scan message still reaches the pool, scans wait while a map run
is queued and use at most 3 slots, so a waiting map can still start. A queued
order older than the 7-day Pub/Sub retention window no longer holds scans, and
the pool marks it failed.

## GCP setup (outside this repo)

### 1. Cloud Build service account permissions

Find the build SA (default legacy):

`226988471174@cloudbuild.gserviceaccount.com`

Or the user-managed Cloud Build SA if you switched.

It needs at least:

- **Artifact Registry**: push to `moyo/worker` (usually `roles/artifactregistry.writer` on the repo or project).
- **Cloud Run**: update the job and worker pool — typically **`roles/run.admin`** on project `senteguard-website`, or equivalent custom permissions including `run.jobs.update` and worker pool update.

If the worker-pools step fails with `PERMISSION_DENIED`, grant `roles/run.admin` to the Cloud Build SA in IAM, wait a minute, and re-run the build.

### 2. Deploy on push to `main`

A push to [`djwide/moyo`](https://github.com/djwide/moyo) `main` starts Cloud
Build trigger `moyo-main`, which runs `cloudbuild.yaml` at the repo root and
updates both the job and the worker pool. GitHub Actions CI still runs tests
only. Pull requests and other branches do not deploy.

The 2nd-gen connection is `moyo-github` in `us-central1`, with repository
`moyo` linked to `https://github.com/djwide/moyo.git`.

Manual fallback remains:

```bash
cd moyo
gcloud builds submit --config=cloudbuild.yaml --project=senteguard-website
```

### 3. Verify after a build

```bash
# Job image
gcloud run jobs describe moyo-report-worker-no-vpc --region=us-central1 \
  --format='value(template.template.containers[0].image)'

# Pool image
gcloud run worker-pools describe moyo-interactive-worker --region=us-central1 \
  --format='value(template.containers[0].image)'
```

Both should end with the same `BUILD_ID` from the successful Cloud Build.

### 4. What this does *not* deploy

- **moyomapwebpage** (Netlify / Firebase functions) — separate pipeline.
- **Worker pool env/secrets** (`SUBSCRIPTION_ID`, API keys, `moyo-worker@…` SA) — only the image and `pool_worker.py` command are updated; change env in Console or export/replace YAML if needed.

### 5. Override pool or region (rare)

```bash
gcloud builds submit --config=cloudbuild.yaml --project=senteguard-website \
  --substitutions=_WORKER_POOL=other-pool,_REGION=us-central1
```
