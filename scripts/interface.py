import os
import subprocess

import gradio as gr

MAX_CLIPS = 5
OUTPUT_DIR = os.getenv("SHORTS_OUTPUT_DIR", "custom_shorts")
THEME = gr.themes.Soft(primary_hue="orange", secondary_hue="gray")

# Simulated timestamps for the demo (the multimodal ranking replaces them).
DUMMY_TIMESTAMPS = ["00:00:05", "00:00:25", "00:01:10", "00:01:50", "00:02:30"]


def creative_ai_clipper(video_path, user_prompt, num_shorts, duration):
    if video_path is None or not user_prompt:
        return [None] * MAX_CLIPS

    num_shorts = int(num_shorts)
    duration = int(duration)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []
    for i in range(min(num_shorts, len(DUMMY_TIMESTAMPS))):
        out_file = os.path.join(OUTPUT_DIR, f"short_{i+1}.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-ss", DUMMY_TIMESTAMPS[i],
            "-t", str(duration),
            "-i", str(video_path),
            "-c:v", "libx264", "-c:a", "aac",
            "-loglevel", "quiet",
            out_file,
        ]
        subprocess.run(cmd, check=False)
        results.append(out_file)

    return results + [None] * (MAX_CLIPS - len(results))


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Smart Short Generator") as demo:
        gr.HTML('<div style="text-align: center; padding: 20px; background-color: #2d2d2d; border-radius: 10px; margin-bottom: 20px;"><h1 style="color: #ff9800; margin-bottom: 0;">SMART SHORT GENERATOR</h1><p style="color: white;">Multimodal short-format workflow</p></div>')

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Video Source")
                video_input = gr.Video(label=None)
                with gr.Group():
                    gr.Markdown("### Parameters")
                    duration_slider = gr.Slider(minimum=4, maximum=15, step=2, value=6, label="Duration (sec)")
                    count_slider = gr.Slider(minimum=1, maximum=MAX_CLIPS, step=1, value=3, label="Number of clips")

            with gr.Column(scale=2):
                gr.Markdown("### Extracted Results")
                with gr.Row():
                    outputs = [gr.Video(label=f"Top {i+1}", interactive=False) for i in range(2)]
                with gr.Row():
                    outputs += [gr.Video(label=f"Top {i+1}", interactive=False) for i in range(2, MAX_CLIPS)]

        with gr.Row(variant="panel"):
            with gr.Column(scale=4):
                user_instruction = gr.Textbox(label="What do you want to extract?", placeholder="Ex: action, smiles...", lines=1)
            with gr.Column(scale=1):
                generate_btn = gr.Button("GENERATE", variant="primary", size="lg")

        generate_btn.click(
            fn=creative_ai_clipper,
            inputs=[video_input, user_instruction, count_slider, duration_slider],
            outputs=outputs,
        )
    return demo


def launch_interface():
    build_interface().launch(
        theme=THEME,
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )


if __name__ == "__main__":
    launch_interface()
