"""Gradio demo for a Hugging Face Space. Set the Space variable TWEETER_MODEL to your model repo id."""

import os

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("TWEETER_MODEL", "your-username/tweeter")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()


def write_tweets(topic: str, start: str, count: int, temperature: float) -> str:
    topic = topic.strip().lower()
    if topic and not topic.startswith("#") and topic.replace("_", "").isalnum():
        topic = "#" + topic
    prompt = (f"Topic: {topic}\nTweet: " if topic else "Tweet: ") + start
    inputs = tokenizer([prompt] * int(count), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=temperature, top_p=0.95,
                             top_k=50, repetition_penalty=1.1, pad_token_id=tokenizer.eos_token_id)
    texts = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return "\n\n---\n\n".join((start + t).split("\nTopic:")[0].strip() for t in texts)


demo = gr.Interface(
    fn=write_tweets,
    inputs=[
        gr.Textbox(label="Topic or hashtag", value="#ai"),
        gr.Textbox(label="Opening words (optional)"),
        gr.Slider(1, 5, value=3, step=1, label="How many"),
        gr.Slider(0.3, 1.5, value=0.9, step=0.1, label="Temperature"),
    ],
    outputs=gr.Markdown(label="Tweets"),
    title="Tweeter",
    description="A small model trained on public X posts (gk4u/x_dataset_3). Output is machine-generated and may be wrong or offensive.",
)

if __name__ == "__main__":
    demo.launch()
