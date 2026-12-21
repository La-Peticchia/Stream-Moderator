import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


MODEL_NAME = "s-nlp/bart-base-detox"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading the rewriting model.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME
).to(device)

model.eval()

print(f"Rewriting model ready. Device: {device}\n")


def detoxify(message):
    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=4,
            do_sample=False
        )

    return tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )