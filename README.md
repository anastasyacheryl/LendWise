# LendWise

LendWise is an AI assistant for Malaysian loan officers. It estimates the risk that a borrower defaults within 12 months, checks affordability and policy rules, and explains the result. This is a student prototype, so the loan officer makes the final decision.

## Run it with Docker
To run LendWise, you need [Docker Desktop](https://www.docker.com/products/docker-desktop/) running and about 4 GB of free disk space. You do not need Python, Node.js, or the source code.

**1. Create a folder with these two files**

- `docker-compose.yml` from this project
- `.env`, a text file with one line:

```
GEMINI_API_KEY=your-key-here
```

On Windows, make sure the file is called `.env` and not `.env.txt`. You can also copy `.env.example`.

**2. Get your own Gemini key (free)**

Sign in to [Google AI Studio](https://aistudio.google.com/apikey) with your Google account, create an API key, and paste it into `.env` without quotes. The key stays on your computer. It is not included in the Docker images or this repository.

LendWise still starts without a key. History and `/predict` continue to work, but the agent and policy chat display a message saying the key is missing.

**3. Start**

In a terminal in that folder:

```
docker compose up -d
```

The first run downloads the images. Once it finishes, open **http://localhost:8080**.

**4. Try it**

1. On **New assessment**, select **Try with sample data**, choose an example, and select **Assess application**. This usually takes 5 to 30 seconds.
2. The results page shows the system recommendation, the rules, an explanation, a PDF, and the agent trace.
3. In **Policy chat**, ask: *What is the maximum tenure for a personal financing product?*
4. **How it works** explains the process, outcomes, and terminology.

## Stop, restart and change the key
| To | Run |
|---|---|
| Stop and keep the data | `docker compose down` |
| Start again, or apply a changed `.env` | `docker compose up -d` |
| See what went wrong | `docker compose logs backend` |

Assessments and PDF reports are stored in the Docker volumes `lendwise_mongo_data` and `lendwise_report_data`. Running `docker compose down -v` deletes those volumes and their data.

## If something does not work
| Problem | Solution |
|---|---|
| "port is already allocated" | Add `APP_PORT=8090` (website) or `API_PORT=8010` (API) to `.env`, restart the app, and use the new port |
| "No Gemini key is set" | Check `.env`, then run `docker compose up -d` |
| "Gemini refused the API key" | Copy the key again from Google AI Studio |
| "Gemini request limit reached" | The free tier has per-minute and per-day limits. Wait a minute and try again; if the limit is still reached, try the next day |

## What runs
| Container | Image | Job |
|---|---|---|
| `frontend` | [`anastasyacheryl/lendwise-frontend:1.2.4`](https://hub.docker.com/r/anastasyacheryl/lendwise-frontend) | React app in nginx. Forwards `/api` to the backend |
| `backend` | [`anastasyacheryl/lendwise-backend:1.2.0`](https://hub.docker.com/r/anastasyacheryl/lendwise-backend) | FastAPI: risk model, policy search, agent. Contains the prebuilt policy index |
| `mongodb` | `mongo:8.0` | Requests, predictions, assessments and chats |

The API documentation is available at http://localhost:8000/docs. The app has no login, so the ports are accessible only from your computer.

## Project folders
| Folder | Content |
|---|---|
| `notebooks/` | Data exploration and modelling |
| `models/` | Trained models and result tables |
| `backend/` | API, RAG and agent, with tests and evaluations ([README](backend/README.md)) |
| `frontend/` | React app ([README](frontend/README.md)) |
| `docs/` | The three BNM policy documents and the charts from the notebook |

## Run the notebook again (optional)
The app does not need the dataset, because the trained model is already in the Docker image. All notebook outputs are saved, so you can read the notebook without running it.

To run it again:

1. Download the [Bondora P2P Loans dataset from Kaggle](https://www.kaggle.com/datasets/marcobeyer/bondora-p2p-loans). It is not in this repository because it is about 230 MB, which is above GitHub's file size limit.
2. Save it as `data/LoanData.csv`.
3. From this folder, run `pip install -r backend/requirements.txt jupyter matplotlib seaborn xgboost`.
4. Start the app, because section 2b.5 of the notebook calls its API. Then run all cells from the `notebooks/` folder.

This overwrites the result files in `models/` and `docs/figures/`.

## Build the images from source
The policy index at `backend/storage/chroma` is not included in Git. First, create it by following the [backend README](backend/README.md); this step uses Gemini quota. Then, from this folder, run:

```
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```

This command also exposes MongoDB on port 27017 for tests.

## Limits
- The model was trained on European loans, so its risk figures are not validated for Malaysia.
- Some decision limits, including the 60% debt service ratio, are assumptions and are labeled as such in the app.
- The model was trained using the application time. LendWise uses the same fixed time for every prediction, so the result does not vary based on when the prediction is made.
- The form combines similar categories from the training data, which makes the estimate less detailed.
