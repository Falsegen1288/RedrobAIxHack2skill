---
title: Redrob AI Candidate Discovery Sandbox
emoji: 🎯
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: mit
---

# Redrob AI Candidate Discovery & Ranking Sandbox

This is a standalone Gradio web application designed for judges to discover, score, and rank candidates using a 7-stage discovery pipeline in-memory.

## Features
1. **File Upload Box**: Accept raw `.jsonl` or `.json` candidate files (up to 100 candidates).
2. **Built-in Sample Checkbox**: Let judges run a demo instantly on our 50-candidate sample file.
3. **Number Slider for K**: Adjust target parameter `K` (number of top candidates to output).
4. **Execution Progress Log**: Live progress of each pipeline stage.
5. **Interactive Results Table**: Display the top `K` candidates sorted by composite score, showing `candidate_id`, `rank`, `score`, and generated `reasoning`.
6. **Download Button**: Download the finalized `submission.csv` containing precisely the top `K` candidates.

---

## Running Locally

### 1. With Python
Make sure you have Python 3.10+ installed.

```bash
# Clone the repository and navigate to sandbox_demo/
cd sandbox_demo/

# Install the required dependencies
pip install -r requirements.txt

# Launch the Gradio application
python app.py
```
Open your browser and navigate to `http://localhost:7860`.

### 2. With Docker
Make sure Docker is installed on your system.

```bash
# Build the Docker image
docker build -t sandbox-demo .

# Run the container
docker run -p 7860:7860 sandbox-demo
```
Open your browser and navigate to `http://localhost:7860`.
