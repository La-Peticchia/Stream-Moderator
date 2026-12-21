import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "textattack/roberta-base-CoLA"

# CoLA task: 0 = unacceptable, 1 = acceptable.
ACCEPTABLE_CLASS_INDEX = 1

# Initial threshold for testing, not yet validated on live chat.
FLUENCY_THRESHOLD = 0.5

MAX_LENGTH = 256


def load_fluency_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading the linguistic acceptability model.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    ).to(device)

    model.eval()

    if model.config.num_labels != 2:
        raise ValueError("The model must have two classes.")

    print(f"Model ready. Device: {device}\n")

    return tokenizer, model, device


def check_fluency(text, tokenizer, model, device):
    if not text.strip():
        return {
            "passed": False,
            "acceptable_score": None,
            "reason": "Empty text"
        }

    # Do not score only a prefix and ignore the rest of the text.
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=False
    )

    if inputs["input_ids"].shape[1] > MAX_LENGTH:
        return {
            "passed": False,
            "acceptable_score": None,
            "reason": (
                f"Text exceeds the {MAX_LENGTH}-token limit "
                "of this check"
            )
        }

    inputs = inputs.to(device)

    with torch.inference_mode():
        logits = model(**inputs).logits

    acceptable_score = torch.softmax(
        logits,
        dim=-1
    )[0, ACCEPTABLE_CLASS_INDEX].item()

    passed = acceptable_score >= FLUENCY_THRESHOLD

    return {
        "passed": passed,
        "acceptable_score": acceptable_score,
        "reason": (
            "Sentence classified as linguistically acceptable"
            if passed
            else "Sentence classified as linguistically unacceptable"
        )
    }


def main():
    tokenizer, model, device = load_fluency_model()

    print("Enter a sentence in English.")
    print("Type /exit to quit.\n")

    while True:
        try:
            text = input("Sentence: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession stopped.")
            break

        if text.lower() == "/exit":
            break

        result = check_fluency(
            text,
            tokenizer,
            model,
            device
        )

        if result["acceptable_score"] is not None:
            print(
                "Acceptability score: "
                f"{result['acceptable_score']:.4f}"
            )

        print(f"Provisional threshold: {FLUENCY_THRESHOLD}")
        print(
            "Check:",
            "PASSED" if result["passed"] else "FAILED"
        )
        print("Reason:", result["reason"])
        print("-" * 70)


if __name__ == "__main__":
    main()