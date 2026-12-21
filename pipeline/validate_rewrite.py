import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from rewriter import detoxify
from fluency_check import load_fluency_model, check_fluency


TOXICITY_MODEL_NAME = "s-nlp/roberta_toxicity_classifier"
TOXICITY_THRESHOLD = 0.7
TOXIC_CLASS_INDEX = 1

FLUENCY_THRESHOLD = 0.5


def load_toxicity_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading the toxicity detector.")

    tokenizer = AutoTokenizer.from_pretrained(
        TOXICITY_MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        TOXICITY_MODEL_NAME
    ).to(device)

    model.eval()

    print(f"Detector ready. Device: {device}\n")

    return tokenizer, model, device


def get_toxicity_score(text, tokenizer, model, device):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(device)

    with torch.inference_mode():
        logits = model(**inputs).logits

    # Two-class model (0 = neutral, 1 = toxic): softmax over both classes.
    return torch.softmax(
        logits,
        dim=-1
    )[0, TOXIC_CLASS_INDEX].item()


def check_residual_toxicity(text, tokenizer, model, device):
    if not text.strip():
        return {
            "passed": False,
            "toxicity_score": None,
            "reason": "Empty rewrite"
        }

    toxicity_score = get_toxicity_score(
        text,
        tokenizer,
        model,
        device
    )

    passed = toxicity_score < TOXICITY_THRESHOLD

    return {
        "passed": passed,
        "toxicity_score": toxicity_score,
        "reason": (
            "Rewrite not classified as toxic"
            if passed
            else "Rewrite still classified as toxic"
        )
    }


def validate_rewrite(original_text, rewrite_text, toxicity, fluency):
    print("=" * 70)
    print("ORIGINAL MESSAGE")
    print(original_text)

    print("\nCANDIDATE REWRITE")
    print(rewrite_text)

    if not rewrite_text.strip():
        return {
            "accepted": False,
            "final_action": "REJECT",
            "reason": "Empty rewrite"
        }

    residual = check_residual_toxicity(
        rewrite_text,
        toxicity["tokenizer"],
        toxicity["model"],
        toxicity["device"]
    )

    if residual["toxicity_score"] is not None:
        print(
            "\nResidual toxicity: "
            f"{residual['toxicity_score']:.4f}"
        )
        print(f"Toxicity threshold: {TOXICITY_THRESHOLD}")
        print("Toxicity result:", residual["reason"])

    if not residual["passed"]:
        return {
            "accepted": False,
            "final_action": "REJECT",
            "reason": residual["reason"]
        }

    fluency_result = check_fluency(
        rewrite_text,
        fluency["tokenizer"],
        fluency["model"],
        fluency["device"]
    )

    if fluency_result["acceptable_score"] is not None:
        print(
            "\nFluency / linguistic acceptability: "
            f"{fluency_result['acceptable_score']:.4f}"
        )
        print(f"Diagnostic threshold: {FLUENCY_THRESHOLD}")
        print(
            "Note: this score does not block publication here "
            "(it does in level3.py)."
        )
        print("Fluency result:", fluency_result["reason"])

    return {
        "accepted": True,
        "final_action": "REWRITE",
        "reason": (
            "Rewrite accepted: it is not empty and not "
            "classified as toxic"
        )
    }


def main():
    toxicity = {
        "tokenizer": None,
        "model": None,
        "device": None
    }

    toxicity["tokenizer"], toxicity["model"], toxicity["device"] = (
        load_toxicity_model()
    )

    fluency = {
        "tokenizer": None,
        "model": None,
        "device": None
    }

    fluency["tokenizer"], fluency["model"], fluency["device"] = (
        load_fluency_model()
    )

    print("Enter a message in English.")
    print("Type /exit to quit.\n")

    while True:
        try:
            original_text = input("Original message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession stopped.")
            break

        if original_text.lower() == "/exit":
            break

        rewrite_text = detoxify(original_text)

        result = validate_rewrite(
            original_text,
            rewrite_text,
            toxicity,
            fluency
        )

        print("\nFINAL ACTION:", result["final_action"])
        print("Reason:", result["reason"])
        print("-" * 70)


if __name__ == "__main__":
    main()
