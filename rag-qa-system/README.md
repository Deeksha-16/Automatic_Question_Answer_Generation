# RAG · QA — Retrieval-Augmented Question & Answer System

**Built by Ritika Singh** — M.Tech CSE, NIT Allahabad  
Extension of the Automatic Q&A Generation and Evaluation System project.

---

## What it does

Extends the original T5/GPT-2-based Q&A generator with a full RAG pipeline:

| Original project | This extension |
|---|---|
| Raw text input | PDF upload + drag-and-drop |
| No retrieval | Keyword-based chunk retrieval |
| Fixed context | Topic-focused context extraction |
| Generate only | Generate + AI-powered evaluation |

**Pipeline:** PDF → Text extraction (pdf.js) → Chunking → Retrieval → Claude API → Questions → AI Evaluation

---

## Setup

### 1. Install dependencies
```bash
npm install
```

### 2. Add your Anthropic API key
```bash
cp .env.example .env
# Edit .env and paste your key from https://console.anthropic.com
```

### 3. Run (starts both the API server and frontend)
```bash
npm run dev
```

Open **http://localhost:5173**

---

## How to use

1. **Upload a PDF** (drag-and-drop or click) — or paste text directly
2. Set an optional **focus topic** (e.g. "reinforcement learning")
3. Pick **question type**: MCQ, Fill-in-blank, or Short answer
4. Click **Generate Questions**
5. View the RAG pipeline: chunks created, context retrieved, Claude called
6. **Answer the questions** in the UI
7. Click **Evaluate** — get per-question scores + overall grade

---

## Tech stack

- **Frontend**: React 18 + Vite
- **PDF parsing**: pdfjs-dist v4
- **Backend proxy**: Express (keeps API key server-side)
- **LLM**: Anthropic Claude Sonnet (claude-sonnet-4-20250514)
- **RAG**: Custom chunker + keyword retrieval (swap for ChromaDB/Pinecone for production)

---

## Project structure

```
rag-qa-system/
├── server.js          — Express proxy for Anthropic API
├── vite.config.js     — Vite + proxy config
├── src/
│   ├── App.jsx        — Main React component (all logic + UI)
│   ├── main.jsx       — Entry point
│   └── index.css      — Base reset
├── .env.example       — API key template
└── package.json
```

---

## Update your profile links

Edit the `RESUME_LINKS` constant at the top of `src/App.jsx`:

```js
const RESUME_LINKS = {
  github:   'https://github.com/YOUR_USERNAME',
  linkedin: 'https://linkedin.com/in/YOUR_PROFILE',
  leetcode: 'https://leetcode.com/YOUR_USERNAME',
};
```

---

## Next upgrades (for resume)

- [ ] Replace keyword retrieval with real embeddings (`text-embedding-3-small`)
- [ ] Add ChromaDB or Pinecone for persistent vector store
- [ ] Multi-PDF support with per-document tracking
- [ ] Teacher dashboard with class-level analytics
- [ ] Export questions to Google Forms / JSON

---

*NXP Semiconductors Technical Intern · ICICST 2026 paper presenter*
