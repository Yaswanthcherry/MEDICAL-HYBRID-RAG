# Free-Tier Cloud Deployment Guide (Next.js Frontend + FastAPI Backend)

This guide deploys the split **Medical Hybrid RAG** stack cleanly at **$0 / low-cost** tiers without touching your `.env` secrets or breaking the Streamlit admin/fallback UI:

- **Frontend (`frontend/`)**: Next.js App Router + Tailwind CSS -> **Vercel** (Free Hobby tier) or **AWS Amplify**.
- **Backend (`app/services/async_rag.py`)**: FastAPI + FAISS + BM25 + LangGraph -> **Render** (Blueprint [`render.yaml`](render.yaml)) or **Hugging Face Spaces (Docker)**.

---

## Option A: Deploy Frontend (`frontend/`) on Vercel + Backend on Render

### 1. Deploy FastAPI Backend on Render
1. Push your repository to GitHub (confirm `.env`, `data/vectorstore/`, `logs/`, and `*.db` stay ignored).
2. In the Render dashboard, click **New -> Blueprint** and select this repository ([`render.yaml`](render.yaml) is detected automatically).
3. In the Render service environment settings for `medical-rag-api`:
   - Set **`GROQ_API_KEY`** (your Groq API key).
   - Optionally set **`API_AUTH_KEY`** / **`API_KEY_SCOPES`** or keep a guest demo key shared with `NEXT_PUBLIC_DEMO_API_KEY`.
   - Set **`ALLOWED_ORIGINS`** to your Vercel domain plus local origins, e.g.:
     ```text
     https://your-app-name.vercel.app,http://localhost:3000,http://127.0.0.1:3000
     ```
4. Wait for Render to pass `/health/live` and `/health/ready` (`AUTO_INGEST_ON_EMPTY=true` automatically loads `data/synthetic_medical_reports.md` on cold boot).
5. Copy the public Render URL, e.g. `https://medical-rag-api.onrender.com`.

### 2. Deploy Next.js UI (`frontend/`) on Vercel
1. Go to [vercel.com/new](https://vercel.com/new) and import your GitHub repository.
2. Set **Root Directory** to `frontend`.
3. Add **Environment Variables**:
   - **`NEXT_PUBLIC_API_URL`** = `https://medical-rag-api.onrender.com` *(no trailing slash)*
   - **`NEXT_PUBLIC_DEMO_API_KEY`** = *(only if your backend sets `API_AUTH_KEY`; leave blank for open Guest Demo Mode)*
4. Click **Deploy**. Vercel runs `npm install` and `npm run build` automatically.

---

## Alternative Option B: AWS Amplify (Frontend) + Hugging Face Spaces Docker (Backend)

### Backend on Hugging Face Spaces (Docker SDK, 16 GB RAM Free Tier)
1. Create a new Space (`SDK: Docker`).
2. Use the root [`Dockerfile`](Dockerfile) (or expose port `7860` via `--port 7860` in Space runtime CMD if required by HF Spaces).
3. Set Space **Secrets**: `GROQ_API_KEY`, `APP_ENV=production`, `AUTO_INGEST_ON_EMPTY=true`, `ALLOWED_ORIGINS=https://main.your-amplify-id.amplifyapp.com`.
4. Copy the direct Space URL (`https://<user>-<space>.hf.space`).

### Frontend on AWS Amplify Hosting
1. Open **AWS Amplify -> Host web app -> GitHub**.
2. Set **Monorepo / App root** to `frontend`.
3. Add environment variable **`NEXT_PUBLIC_API_URL`** pointing to your Render or HF Spaces backend URL.
4. Deploy with default Next.js build settings (`npm ci && npm run build`).

---

## Local Verification Commands

```powershell
# Terminal 1: Start FastAPI backend
.\venv\Scripts\uvicorn.exe app.services.async_rag:app --host 0.0.0.0 --port 8000 --workers 1

# Terminal 2: Start Next.js UI
cd frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open **http://localhost:3000** for the calm Patient & Clinician UI (Streamlit remains available at `streamlit run streamlit_app.py` on port `8501` as your admin/research cockpit).
