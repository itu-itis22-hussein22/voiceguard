"""Gradio web demo: upload or record a clip, pick a model version (or compare all), get real / fake."""
from __future__ import annotations

import gradio as gr

from .detector import Detector

VERDICT = {
    "fake": "## 🚨 Likely AI-generated",
    "real": "## ✅ Likely real speech",
    "uncertain": "## ⚠️ Uncertain – needs human review",
}
ICON = {"fake": "🚨 fake", "real": "✅ real", "uncertain": "⚠️ uncertain"}
ALL = "Compare all versions"


def build_ui(det: Detector) -> gr.Blocks:
    choices = [(f"{mid} – {h.description}", mid) for mid, h in det.heads.items()] + [(ALL, "all")]

    def model_card(mid):
        if mid == "all":
            return "Scores the clip with every version. The clip is encoded once, so this is barely slower."
        h = det.heads[mid]
        acc = h.config.get("acceptance")
        acc_txt = "" if not acc else (" · acceptance rules R1–R4: " + ("passed" if acc.get("accepted") else "failed"))
        return (f"**{mid}** (`{h.version}`) · threshold {h.threshold:.2f}{acc_txt}\n\n"
                f"Trained on: {h.config.get('trained_on', '–')}")

    def run(path, mid):
        if path is None:
            return "Upload or record a clip first.", None, None
        try:
            a = det.analyze_file(path, ["all"] if mid == "all" else [mid])
        except ValueError as e:
            return f"**Error:** {e}", None, None
        rows = [[p.model_id, ICON[p.decision], round(p.score, 2), round(p.threshold, 2)] for p in a.predictions]
        info = f"Clip {a.duration_s:.1f} s · processed in {a.latency_ms:.0f} ms"
        if mid == "all":
            n_fake = sum(p.decision == "fake" for p in a.predictions)
            head = f"## {n_fake} of {len(a.predictions)} versions say fake\n{info}"
        else:
            head = f"{VERDICT[a.predictions[0].decision]}\n{info}"
        return head, rows, a.stats

    with gr.Blocks(title="VoiceGuard") as demo:
        gr.Markdown(
            "# VoiceGuard\n"
            "Is this voice real or AI-generated? Upload or record a short English clip "
            "(up to 30 s; the first 4 s of speech are used). Audio is not stored."
        )
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Speech clip")
                model = gr.Dropdown(choices, value=det.default_model, label="Model version")
                card = gr.Markdown(model_card(det.default_model))
                btn = gr.Button("Check", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                table = gr.Dataframe(headers=["model", "decision", "score", "threshold"],
                                     label="Scores (higher = more likely fake; fake if score ≥ threshold)",
                                     interactive=False)
                with gr.Accordion("Audio statistics", open=False):
                    stats = gr.JSON()
        model.change(model_card, model, card)
        btn.click(run, inputs=[audio, model], outputs=[verdict, table, stats])
        gr.Markdown(
            "_Scores are not probabilities, and each version has its own threshold. Research prototype "
            "(YZV 448E): it misses many fakes from unseen TTS tools and flags some real speakers, "
            "especially non-native ones, as fake._"
        )
    return demo
