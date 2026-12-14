# MLOps-Vera

[![CI](https://github.com/mlops-2627q1-mds-upc/MLOps-Vera/actions/workflows/ci.yml/badge.svg)](https://github.com/mlops-2627q1-mds-upc/MLOps-Vera/actions/workflows/ci.yml)

**Detecting real vs. AI-generated images** — built, deployed, and monitored following MLOps and software-engineering best practices.

> Lab project for *Machine Learning Systems in Production (MLOps)* — Master in Data Science, UPC · 2026–2027, Q1.

## Scope

Team **Vera** develops an ML component that classifies an input image as **real** or **AI-generated**, and operates it end-to-end as a production service. The emphasis of the course is the *engineering around the model* — reproducibility, quality assurance, deployment, and monitoring — rather than maximizing raw accuracy.

- **Task:** binary image classification (real vs. AI-generated)
- **Data:** [Defactify / MS-COCOAI](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset) — real MS COCO photos vs. images from five recent generators (SD 2.1, SDXL, SD 3, DALL·E 3, MidJourney v6); 96k images, CC BY 4.0
- **Serving:** exposed as a REST API (FastAPI) and packaged with Docker
- **Focus:** apply MLOps practices across six milestones, from inception to monitoring

## Dataset

[Defactify / MS-COCOAI](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset)
([paper](https://arxiv.org/abs/2601.00553)), CC BY 4.0: 16k real MS COCO photos and 80k images
generated from the same captions by five recent generators. We chose it over CIFAKE (one dated
generator at 32×32) and over larger benchmarks such as OpenFake (~3.4 TB) because it uses modern
generators while staying small enough to version and train on a laptop. The pipeline works on a
caption-grouped subsample (800 captions, 7,734 images) pinned to a fixed dataset revision. See the
[dataset card](docs/dataset_card.md) and [`notebooks/data-exploration.ipynb`](notebooks/data-exploration.ipynb).

## Project structure

Based on [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).

```
├── data/                  # Versioned with DVC (not Git)
│   ├── raw/defactify/     #   untouched images + metadata (stage `download`)
│   ├── interim/           #   image metadata table for data validation (stage `image_metadata`)
│   └── processed/
│       ├── defactify_224/ #   cropped, resized, re-encoded images (stage `preprocess`)
│       ├── splits/        #   caption-grouped train/val/test CSVs (stage `split`)
│       └── embeddings/    #   frozen-backbone features per split (stage `embed`)
├── docs/                  # Dataset card and model card
├── mlops_vera/            # Python package
│   ├── config.py          #   paths and params.yaml loader
│   ├── dataset.py         #   stage `download`
│   ├── features.py        #   stage `preprocess`
│   ├── split.py           #   stage `split`
│   ├── metadata.py        #   stage `image_metadata`
│   ├── validate.py        #   stage `validate_data` (Great Expectations)
│   ├── modeling/          #   stages `embed`, `train`, `evaluate`, `logo`, `learning_curve`;
│   │                      #   `predict`: serving path (raw image -> decision)
│   ├── api/               #   REST API that serves the model (FastAPI), with its metrics
│   └── monitoring/        #   stage `drift_reference`; `traffic`: test traffic for the monitoring
├── monitoring/            # Drift service (Alibi Detect), Prometheus, Alertmanager, Grafana
├── models/                # Trained classifier and drift reference (DVC)
├── notebooks/             # Exploratory data analysis
├── reports/               # LaTeX report, milestone write-ups, metrics/ (DVC metrics)
├── secrets/               # Placeholder of the Discord webhook; the real one is git-ignored
├── tests/                 # Pytest suite: unit tests (offline) and model tests (need dvc pull)
├── dvc.yaml / dvc.lock    # Pipeline definition and its locked state
├── params.yaml            # Pipeline hyper-parameters
├── pyproject.toml / uv.lock
├── Dockerfile             # Image of the API, with the classifier and the CLIP weights
├── docker-compose.yml     # How the API and its monitoring run on the VM
└── Makefile               # make requirements | data | train | validate | api | docker-up | test | lint | qa
```

## How to run

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12).

**1. Install and set up access.** Data, models and experiments live on
[DagsHub](https://dagshub.com/AdriSegurao/MLOps-Vera), which serves DVC data only to signed-in
users. Create a free account and an access token (User settings → Tokens), then:

```bash
make requirements                                    # uv sync
uv run dvc remote modify origin --local auth basic
uv run dvc remote modify origin --local user <dagshub-username>
uv run dvc remote modify origin --local password <dagshub-token>
cp .env.example .env                                 # MLflow: same username and token
```

Both files are git-ignored. Without `.env`, MLflow runs are logged locally to `./mlflow.db`
(`uv run mlflow ui`). If `dvc pull` reports missing files, the DVC token is the usual cause.

**2. Get the data and the model**, either by downloading what the pipeline produced or by
rebuilding it from Hugging Face:

```bash
uv run dvc pull     # data, embeddings and trained model (~760 MB)
uv run dvc repro    # or re-run the stages whose code, params or inputs changed
uv run dvc status   # "Data and pipelines are up to date" = workspace matches dvc.lock
```

Single parts of the pipeline: `make data` (download → split), `make validate` (Great
Expectations), `make train` (embed → train), `make evaluate` (final evaluation on the held-out
test split), `make logo` (leave-one-generator-out). Results:
`uv run dvc metrics show` and `uv run dvc plots show`.

**3. Run experiments.** Hyper-parameters live in `params.yaml`; override them per experiment:

```bash
uv run dvc exp run -n clip-C0.1 -S train.C=0.1
uv run dvc exp show -A
```

Every stage logs a run to [MLflow](https://dagshub.com/AdriSegurao/MLOps-Vera.mlflow), including
its CodeCarbon energy and emissions.

**4. Serve the model** as a REST API. It needs the trained model of step 2
(`models/classifier.joblib`) and downloads the CLIP weights (~600 MB) the first time.

```bash
make api                                                      # stop it with Ctrl+C
curl --data-binary @photo.jpg http://localhost:8080/predict   # in another terminal
```

```json
{"label": "ai_generated", "score": 0.86, "threshold": 0.57, "model_version": "b818d14"}
```

You can also upload an image in the browser, at <http://localhost:8080/docs>, where every endpoint
is documented:

| Endpoint | Answer |
| --- | --- |
| `POST /predict` | The label, the score (probability that the image is AI-generated), the threshold it is compared with and the model version (Git commit). The request body is the image file itself, not a form. |
| `GET /health` | 200 while the service is running. |
| `GET /ready` | 200 once the model is loaded, a few seconds after the start. Until then, or if it cannot be loaded (the log says why), `/ready`, `/predict` and `/model` answer 503. |
| `GET /model` | The model version, the threshold and the results of the model on the held-out test split: every metric with its 95% confidence interval, overall and for each generator (see the [model card](docs/model_card.md)). |

An invalid upload gets an error that says what is wrong: 415 if it is not a JPEG, PNG or WEBP file,
413 if it exceeds 10 MB or 52 megapixels, and 400 if the image is damaged. Images are only
processed in memory, never stored.

**Or serve it with Docker, with its monitoring.** The image of the API contains the classifier,
its test results and the CLIP weights, so it needs no network once built, and it reports the
commit it was built from as `model_version`:

```bash
uv run dvc pull models/classifier.joblib models/drift_reference.npz   # what the images contain
make docker-up                                                       # build and start everything
make docker-down                                                     # stop it
```

`make docker-up` returns once the API is ready, on the same port 8080, with its monitoring (see
step 6). It uses [`docker-compose.yml`](docker-compose.yml), which runs the services as on the VM:
they restart after a crash and cannot write to disk, and the API gets at most 2 GB of memory. CI
publishes the images of every commit of `main` to the GitHub Container Registry, so the VM only
needs Docker, this file, the `monitoring/` folder and the URL of the Discord webhook for the
alerts, in a git-ignored file that `.env` names (see [`.env.example`](.env.example)):

```bash
TAG=<commit> docker compose up -d --no-build   # TAG=latest (the default) is the last one of main
```

**5. Quality checks.**

```bash
make test       # pytest with coverage (model tests need `dvc pull`; skip them with -m "not model")
make lint       # ruff + pylint
make lockcheck  # dvc.lock is up to date with the code and params.yaml
make qa         # lint, data validation, tests, notebook lint and the dvc.lock check
```

The same checks run on every pull request with GitHub Actions, see
[Continuous integration](CONTRIBUTING.md#continuous-integration). The drift service has its own
environment and tests: `make test-drift`.

**6. Monitoring.** `make docker-up` also starts:

| Service | What it does |
| --- | --- |
| [Grafana](http://localhost:3000) | Dashboard *MLOps-Vera*: availability, latency against the 300 ms of NFR-8, errors, decisions, distribution of the scores, drift and resources. Anonymous read-only access; the admin password is `GRAFANA_ADMIN_PASSWORD` in `.env`. |
| [Prometheus](http://localhost:9090/alerts) | Collects the metrics of the API (`/metrics`), of the drift service and of the machine (node-exporter) every 15 s, and evaluates the [alert rules](monitoring/prometheus/alerts.yml): each says what is wrong and what to check first. |
| [Alertmanager](http://localhost:9093) | Posts the alerts that fire to the team's Discord channel, one message per rule, again every 4 hours while it fires and once it is resolved ([configuration](monitoring/alertmanager/alertmanager.yml)). The URL of the webhook is a secret, read from a git-ignored file: without it, the alerts are only seen in Prometheus and Grafana. |
| Drift service | [Alibi Detect](monitoring/drift/drift_service.py) compares the last 200 images that the API classified with the training images (KS tests on the principal components of their CLIP features) and their scores with those of the validation split, every 50 images. The API sends it the features and the score of each image, never the image. |

The drift service compares with `models/drift_reference.npz`, which the DVC stage
`drift_reference` builds (`make drift-reference`) and which also estimates its false alarm rate
(`reports/metrics/drift_reference.json`). To see the monitoring react, send held-out images,
unchanged or edited:

```bash
make traffic              # 300 images like the training images: no drift
make traffic SHIFT=blur   # blurred (or dark, grayscale, noise, small): drift within 200 images
```

## Licence

The code and the trained model are released under the [MIT licence](LICENSE). The data is not part of the repository: the
Defactify dataset is licensed under CC BY 4.0 and its real images follow MS COCO's terms (see the
[dataset card](docs/dataset_card.md)).
