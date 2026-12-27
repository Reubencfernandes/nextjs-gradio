from pathlib import Path
from threading import Thread

import spaces  # Import it before torch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

import gradio as gr
from nextjs_gradio import mount_nextjs

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
# On a ZeroGPU Space this is "cuda", and @spaces.GPU attaches a GPU during each call.
# Anywhere else @spaces.GPU does nothing, so the same code also runs on a CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).to(DEVICE)

app = gr.Server()

@app.api(name="echo")
def echo(message: str) -> str:
    return message

@app.api(name="generate")
@spaces.GPU
def generate(prompt: str) -> str:  # type: ignore
    """Streams the reply: each value is the text so far."""
    if len(prompt) > 4000:
        raise gr.Error("The prompt can have at most 4000 characters.")
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(DEVICE)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60
    )
    errors = []

    def run_model():
        try:
            model.generate(**inputs, streamer=streamer, max_new_tokens=256)
        except Exception as error:
            errors.append(error)
            streamer.end()  # Otherwise the loop below keeps waiting

    Thread(target=run_model).start()
    reply = ""
    for token in streamer:
        reply += token
        yield reply
    if errors:
        raise gr.Error(f"The model failed: {errors[0]}")

mount_nextjs(app, Path(__file__).parent / "frontend")

if __name__ == "__main__":
    app.launch(show_error=True)
