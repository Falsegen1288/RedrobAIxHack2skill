# Redrob AI Candidate Ranking Pipeline — Team Statlord

This repository contains the intelligent, 7-stage candidate ranking pipeline developed by **Team Statlord** (Anik Panja & Anushka Sugandh) for the Redrob Intelligent Candidate Discovery & Ranking Challenge. 

The pipeline is optimized to find the top 100 candidates for the **Senior AI Engineer, Founding Team** role from a pool of 100,000 candidates.

---

## 🏗️ Architecture Overview

The pipeline leverages rule-based reasoning, dense semantic retrieval, behavioral signals, and deterministic reasoning. It consists of 7 modular stages:

```mermaid
flowchart TD
    A["candidates.jsonl\n(100k candidates)"] --> B["rank.py\n(Entry Point)"]
    B -->|"Fast Path\n(Default)"| C["Load Stage 6 Artifacts\n(stage6_reasoned.csv)"]
    B -->|"Full Path\n(--full)"| D["Run Complete 7-Stage Pipeline"]
    
    C --> E["Stage 7: Sort & Select\n(submission.csv)"]
    D --> E
    E --> F["submission.csv\n(Top 100 Ranked)"]

    subgraph "7-Stage Pipeline Details"
        D1["Stage 1: Validation & Flattening\n(orjson, schema validation)"] --> D2["Stage 2: Honeypot Detection\n(35 signals, filters ~32%)"]
        D2 --> D3["Stage 3: Qualification Scoring\n(15 signals, reduces to ~2.2k)"]
        D3 --> D4["Stage 4: Dense Retrieval\n(BGE embeddings similarity)"]
        D4 --> D5["Stage 5: Behavioral Compositing\n(Availability, compensation, etc.)"]
        D5 --> D6["Stage 6: Reasoning Generation\n(Deterministic LLM-free reasoning)"]
        D6 --> E
    end
```

---

## ⚡ Quick Start

### 1. Install Dependencies
Ensure you have Python 3.12+ installed, then install the required packages:
```bash
pip install -r requirements.txt
```

### 2. Generate Submission (Fast Path)
The pipeline is pre-packaged with pre-computed Stage 6 artifacts (`stage6_artifacts/stage6_reasoned.csv`) allowing you to generate the final validated submission in less than a second:
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

### 3. Re-run the Full Pipeline (Full Path)
To reproduce the entire pipeline end-to-end (validation, honeypot scanning, embedding generation, dense retrieval, and reasoning) from scratch:
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv --full
```
*Note: The full run takes approximately 3–5 minutes on CPU.*

---

## 📊 Pipeline Stages

### Stage 1: Ingestion & Flattening
* **What it does**: Parses the raw nested JSONL dataset using `orjson`, validates against the JSON Schema, and flattens into a tabular CSV structure.
* **Key script**: `run_stage1.py`, `export_csv.py`, `enrich_dataset.py`

### Stage 2: Honeypot Scan (Honeypot Filter)
* **What it does**: Screens candidates against 35 distinct honeypot signals (e.g. impossible graduation dates, experience/age mismatches, fictional/banned companies).
* **Result**: Filters out ~32% of candidates with 100% precision.
* **Key script**: `run_honeypot_scan.py`, `score_stage2.py`, `apply_honeypot_decisions.py`

### Stage 3: Qualification Scorer
* **What it does**: Computes suitability scores based on 15 core parameters (must-have skill flags, tenure, job hopping rate, current notice period).
* **Result**: Reduces candidates to a qualified pool of 2,191 profiles.
* **Key script**: `stage3_scorer.py`

### Stage 4: Semantic Retrieval (Dense Retrieval)
* **What it does**: Generates embeddings using `BAAI/bge-small-en-v1.5` and computes cosine similarity against a structured job description query.
* **Result**: Selects the top 500 candidate profiles.
* **Key script**: `stage4/calibrate_threads.py`, `stage4/embed_offline.py`, `stage4/rank_online.py`

### Stage 5: Behavioral Compositing
* **What it does**: Scores the candidate's profile based on platform signals across 4 weighted families: Availability (35%), Engagement (25%), Compensation Fit (25%), and Profile Trust (15%). Integrates these with the semantic scores (70/30 split).
* **Key script**: `stage5/behavioral_scorer.py`

### Stage 6: Reasoning Engine
* **What it does**: Runs a deterministic, rule-based reasoning engine that crafts unique, grammatically perfect 1-2 sentence rationales for why each candidate is a fit, referencing their actual experience, skills, and platform preferences.
* **Key script**: `stage6/run_stage6.py`, `stage6/reasoning_engine.py`

### Stage 7: Submission Assembly
* **What it does**: Sorts candidates by composite score (descending) and candidate_id (ascending as tie-breaker), assigns ranks (1-100), and outputs `submission.csv`.
* **Key script**: `stage7/build_submission.py`

---

## 🛠️ Verification
You can verify the final submission CSV against the challenge requirements using the official validator:
```bash
python validate_submission.py submission.csv
```

---

## 📄 Submission Metadata
For organizers, the full metadata is available in [submission_metadata.yaml](file:///c:/Users/user/Downloads/[PUB] India_runs_data_and_ai_challenge/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/submission_metadata.yaml).
