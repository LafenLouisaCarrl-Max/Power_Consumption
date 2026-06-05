"""
energy_monitor.py
Energy Consumption Anomaly Monitor
For Smart Metering in African Utilities
---------------------------------------
Analyzes power consumption reports for anomalies.
Uses NLP to classify verbal consumption summaries.
Requirements:
pip install transformers gradio torch
"""

from transformers import pipeline
import gradio as gr

print("Loading NLP model for consumption analysis...")
text_pipe = pipeline(
"text-classification",
model="distilbert-base-uncased-finetuned-sst-2-english",
device=-1
)
print("Ready!")

# ─────────────────────────────────────────────────────────────────
# ANALYSIS FUNCTION
# ─────────────────────────────────────────────────────────────────

def analyze_consumption(
feeder_name,
current_consumption,
expected_consumption,
comments,
auto_report
):
    """
    Analyzes power consumption data and flags anomalies.
   Args:
     feeder_name: String — name of the feeder/circuit
     current_consumption: Float — current reading in kWh
     expected_consumption: Float — expected/baseline reading
   comments: String — engineer's verbal comments
   auto_report: Bool — whether to generate a full report
   Returns:
     anomaly_status: String
     deviation_info: String
     full_report: String
     """
    
    # Numerical analysis
    if expected_consumption > 0:
        deviation_pct = ((current_consumption - expected_consumption) /expected_consumption) * 100
    else:
        deviation_pct = 0.0

    # Determine anomaly level from numbers
    if abs(deviation_pct) > 30:
        num_status ="CRITICAL"
        num_color ="🔴"
    elif abs(deviation_pct) > 15:
        num_status ="WARNING"
        num_color ="🟡"
    elif abs(deviation_pct) > 5:
        num_status ="MINOR DEVIATION"
        num_color ="🟠"
    else:
        num_status ="NORMAL"
        num_color ="🟢"

    # NLP analysis of comments (if provided)
    nlp_result = None
    if comments.strip():
        nlp_result = text_pipe(comments)[0]

    #combine signals
    anomaly_status = f"{num_color} {num_status} — {feeder_name}\n"

    if nlp_result and nlp_result["label"] == "NEGATIVE" and nlp_result["score"] > 0.7: 
        anomaly_status += f"⚠️ Engineer's comments suggests a problem. (NLP:{nlp_result['score']:.1%})\n"
    elif nlp_result:
        anomaly_status += f"✅ Engineer's comments seem normal. (NLP:{nlp_result['score']:.1%})\n"
    else:
        anomaly_status += "ℹ️ No engineer comments provided.\n"

    # Deviation breakdown
    direction = "above" if deviation_pct > 0 else "below"   
    deviation_info = (
        f"Current: {current_consumption:.1f}kwh\n"
        f"expected ({expected_consumption:.1f} kWh\n" 
        f"Deviation: {abs(deviation_pct):.1f}% {direction} baseline."
    )

    # Optional full report
    full_report = ""
    if auto_report:
        full_report = f"""
            POWER CONSUMPTION ANOMALY REPORT
            =================================
            Feeder/circuit: {feeder_name}\n
            Status: {num_status}
            Deviation: {deviation_pct:+.1f}%

            NUMERICAL ANALYSIS:
              - Current Consumption: {current_consumption:.2f} kWh\n
              - Baseline Expected: {expected_consumption:.2f} kWh\n
              - Absolute difference: {abs(current_consumption - expected_consumption):.2f} kWh
              
            ENGINEER COMMENTS:
               "{comments if comments.strip() else 'None provided'}"
        
            NLP ANALYSIS OF COMMENTS:
            {f"Sentiment: {nlp_result['label']} ({nlp_result['score']:.1%} confidence)" if nlp_result else "No comments to analyze"}
            
            RECOMMENDED ACTION:
            { "Immediate investigation required. Possible theft, fault, or meter error." if num_status == "CRITICAL" 
             else "Schedule inspection within 48 hours." if num_status == "WARNING" 
             else "Monitor for 3 more readings before escalating." if num_status == "MINOR DEVIATION" 
             else "No action required. Continue normal monitoring."}
            """.strip()
    return anomaly_status, deviation_info, full_report

# ─────────────────────────────────────────────────────────────────
# GRADIO INTERFACE
# ─────────────────────────────────────────────────────────────────

with gr.Blocks(theme=gr.themes.Base(), title="Energy Monitor") as app:
    gr.Markdown("""
     # 🔌 Smart Energy Consumption Monitor
     ### Anomaly Detection for Distribution Feeders — Sub-Saharan Africa
     """)
    
    with gr.Row():
        with gr.Column():
            # gr.Textbox for feeder name
            feeder_input = gr.Textbox(
             label="Feeder / Circuit Name",
             placeholder="e.g. Bastos-F3, Douala-Akwa-LV-12",
             value="Feeder-01",
            )

            # gr.Number — numerical input with up/down arrows
            # minimum/maximum: valid range (prevents garbage input)
            current_input = gr.Number(
                label="Current Consumption (kWh)",
                value=1500.0,
                minimum=0.0,
                maximum=100000.0,
            )

            expected_input = gr.Number(
                label="Expected / Baseline Consumption (kWh)",
                value=1200.0,
                minimum=0.0,
                maximum=100000.0,
            )

            comments_input = gr.Textbox(
                label="Engineer Comments (optional)",
                placeholder="e.g. 'Noticed unusual demand spike after 6pm, possible illegal connection nearby.'",
                lines=3,
            )

            # gr.Checkbox — a tick box
            # value=True means checked by default
            report_checkbox = gr.Checkbox(
                label="Generate Full Report",
                value=True
            )

            # Button
            analyze_btn = gr.Button("⚡ Analyze", variant= "primary")

        with gr.Column():
            anomaly_output = gr.Textbox(
                label=" 🚦 Anomaly Status",
                lines=4,
                interactive=False,
            )

            deviation_output = gr.Textbox(
                label=" 📊 Deviation Details",
                lines=4,
                interactive=False,
            )
            
            # gr.Textbox for the optional full report
            full_report_output = gr.Textbox(
                label=" 📄 Full Report",
                lines=12,
                interactive=False,
            )    

    # Button click handler
    analyze_btn.click(
        fn = analyze_consumption,
        inputs=[
            feeder_input,
            current_input,
            expected_input,
            comments_input,
            report_checkbox
        ],
        outputs=[
            anomaly_output,
            deviation_output,
            full_report_output
        ]
    ) 

    # Example scenarios
    gr.Examples(
        examples=[
            ["Bastos-F3 (Yaoundé)", 1850.0, 1200.0, "Significant load increase post-18h00, origin unknown.", True],
            ["Douala-Akwa-LV-12", 1195.0, 1200.0, "All normal. Monthly inspection completed.", True],
            ["Kumasi-Industrial-F7", 450.0, 3200.0, "Feeder underloaded. Three factories shutdown due to strike.", True],
            ["Lagos-Island-MV-4", 4200.0, 1100.0, "Meter tampering suspected. Physical inspection required.", True],
        ],
        inputs=[feeder_input, current_input, expected_input, comments_input, report_checkbox],
        label=" 📚 Example Scenarios"
    ) 

app.launch(
    share=True, 
    server_port=7862
    )          