import sys
import os
import orjson
import tempfile
import pandas as pd
from pathlib import Path

# Ensure the sandbox_demo directory is in the path
DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

import gradio as gr
from sandbox_runner import run_in_memory_pipeline

# -----------------------------------------------------------------------------
# File Parser Helper
# -----------------------------------------------------------------------------
def load_candidates_from_file(file_path: Path):
    candidates = []
    parse_errors = []
    
    file_path = Path(file_path)
    if file_path.suffix.lower() == ".json":
        try:
            with open(file_path, "rb") as f:
                data = orjson.loads(f.read())
                if isinstance(data, list):
                    candidates = data
                else:
                    candidates = [data]
        except Exception as e:
            parse_errors.append(f"Failed to parse JSON file: {e}")
    else:
        # JSONL
        with open(file_path, "rb") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    candidates.append(orjson.loads(line))
                except Exception as e:
                    parse_errors.append(f"Line {line_num} parse error: {e}")
    return candidates, parse_errors


# -----------------------------------------------------------------------------
# Gradio Callback
# -----------------------------------------------------------------------------
def process_pipeline(file_obj, use_sample, k, progress=gr.Progress()):
    # 1. Load candidates
    if use_sample:
        sample_path = DEMO_DIR / "sample_candidates.json"
        if not sample_path.exists():
            return None, f"Error: Sample candidates file not found at {sample_path}", None, None
        with open(sample_path, "rb") as f:
            candidates = orjson.loads(f.read())
    else:
        if file_obj is None:
            return None, "Error: Please upload a candidate JSON/JSONL file or check 'Use built-in sample'.", None, None
        
        file_path = Path(file_obj.name)
        try:
            candidates, parse_errors = load_candidates_from_file(file_path)
            if parse_errors:
                print("Parse errors during upload validation:", parse_errors)
        except Exception as e:
            return None, f"Failed to load uploaded file: {e}", None, None
            
    if not candidates:
        return None, "Error: No candidates loaded from input.", None, None
        
    # 2. Run runner pipeline in-memory
    try:
        submission_df, pipeline_logs, invalid_count, filtered_count = run_in_memory_pipeline(candidates, int(k), progress=progress)
    except Exception as e:
        import traceback
        err_msg = f"Pipeline execution failed: {e}\n{traceback.format_exc()}"
        return None, err_msg, None, None
        
    if submission_df is None or submission_df.empty:
        log_str = "\n".join(pipeline_logs)
        return None, f"Pipeline completed, but no candidates qualified.\n\nLogs:\n{log_str}", None, None
        
    # 3. Create downloadable submission.csv
    temp_dir = tempfile.gettempdir()
    csv_path = os.path.join(temp_dir, "submission.csv")
    submission_df.to_csv(csv_path, index=False, encoding="utf-8")
    
    log_text = "\n".join(pipeline_logs)
    
    # Summary stats
    summary_markdown = f"""
    ### 📊 Pipeline Run Summary
    - **Total Ingested**: `{len(candidates)}`
    - **Schema Validation Failures**: `{invalid_count}`
    - **Honeypot / Fit Disqualified**: `{filtered_count}`
    - **Qualified & Ranked**: `{len(submission_df)}`
    
    *Execution completed successfully in-memory!*
    """
    
    return submission_df, log_text, summary_markdown, csv_path


# -----------------------------------------------------------------------------
# Styling & Theme Definition
# -----------------------------------------------------------------------------
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate"
).set(
    body_background_fill="#0b0f19",
    block_background_fill="#111827",
    block_label_text_color="#94a3b8",
    button_primary_background_fill="linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
    button_primary_text_color="#ffffff",
    table_even_background_fill="#1f2937",
    table_odd_background_fill="#111827"
)

css = """
body {
    background-color: #0b0f19;
}
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}
.app-header {
    text-align: center;
    margin-bottom: 2.5rem;
}
.app-header h1 {
    background: linear-gradient(135deg, #a78bfa 0%, #6366f1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    font-size: 2.5rem;
    letter-spacing: -0.05em;
    margin-bottom: 0.5rem;
}
.app-header p {
    color: #94a3b8;
    font-size: 1.1rem;
}
.primary-btn {
    border: none !important;
    font-weight: 600 !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
}
.primary-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
}
"""

# -----------------------------------------------------------------------------
# Gradio Interface Blocks
# -----------------------------------------------------------------------------
with gr.Blocks(theme=theme, css=css, title="Sandbox Web App Demo") as demo:
    
    with gr.Row():
        gr.HTML(
            """
            <div class="app-header">
                <h1>🎯 Redrob AI Candidate Discovery & Ranking Sandbox</h1>
                <p>Upload a candidate pool, adjust parameters, run the full 7-stage pipeline in-memory, and inspect details instantly.</p>
            </div>
            """
        )
        
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🛠️ Input Parameters")
            file_input = gr.File(
                label="Upload raw candidate dataset (.json or .jsonl)",
                file_types=[".json", ".jsonl"],
                type="filepath",
                interactive=True
            )
            use_sample_chk = gr.Checkbox(
                label="Use built-in 50-candidate sample file",
                value=True
            )
            k_slider = gr.Slider(
                label="Target parameter K (output count)",
                minimum=1,
                maximum=100,
                value=100,
                step=1
            )
            run_btn = gr.Button("🚀 Run Discovery Pipeline", elem_classes="primary-btn")
            
        with gr.Column(scale=2):
            gr.Markdown("### ⚙️ Pipeline Execution Logs & Summary")
            summary_box = gr.Markdown("*Run the pipeline to see summary stats...*")
            logs_box = gr.Textbox(
                label="Progress Log",
                lines=10,
                placeholder="Log outputs will appear here...",
                interactive=False
            )
            
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🏆 Top K Candidate Rankings")
            output_table = gr.Dataframe(
                headers=["candidate_id", "rank", "score", "reasoning"],
                datatype=["str", "number", "number", "str"],
                wrap=True,
                interactive=False
            )
            download_btn = gr.File(
                label="Download submission.csv",
                interactive=False
            )
            
    # Define interactions
    def toggle_file_input(use_sample):
        return gr.update(interactive=not use_sample, value=None)
        
    use_sample_chk.change(
        fn=toggle_file_input,
        inputs=[use_sample_chk],
        outputs=[file_input]
    )
    
    # Handle initial state: if use_sample_chk is checked, file_input should be non-interactive
    demo.load(
        fn=lambda: gr.update(interactive=False),
        inputs=[],
        outputs=[file_input]
    )

    run_btn.click(
        fn=process_pipeline,
        inputs=[file_input, use_sample_chk, k_slider],
        outputs=[output_table, logs_box, summary_box, download_btn]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
