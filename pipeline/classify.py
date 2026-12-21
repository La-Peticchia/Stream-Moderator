import json
import logging
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "jigsaw-toxic-classifier"

if not (MODEL_DIR / "model.safetensors").is_file():
    raise FileNotFoundError(
        f"Model weights not found in:\n{MODEL_DIR}\n"
        "Download model.safetensors from the Google Drive link in the "
        "README and put it directly inside the model directory."
    )

logger.info("Loading the toxicity classifier.")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

with open(
    MODEL_DIR / "decision_threshold.json",
    encoding="utf-8"
) as file:
    threshold = float(json.load(file)["threshold"])

model.eval()

logger.info("Model directory: %s", MODEL_DIR)
logger.info("Number of labels: %s", model.config.num_labels)
logger.info("Label mapping: %s", model.config.id2label)
logger.info("Problem type: %s", model.config.problem_type)
logger.info("Decision threshold: %.4f", threshold)

logger.info(
    "Classifier ready. Decision threshold: %.4f\n",
    threshold
)


def classify_comment(comment: str):
    logger.info("Evaluating whether the message is toxic.")

    inputs = tokenizer(
        comment,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.inference_mode():
        logits = model(**inputs).logits

    # Class 0 = NON_TOXIC, class 1 = TOXIC.
    prob_toxic = torch.softmax(
        logits,
        dim=-1
    )[0, 1].item()

    prediction = (
        "TOXIC"
        if prob_toxic >= threshold
        else "NON_TOXIC"
    )

    logger.info("Toxicity score: %.4f", prob_toxic)
    logger.info("Prediction: %s", prediction)

    return prob_toxic, prediction


def process_level1(comment: str):
    logger.info("\n[LEVEL 1]\n")
    logger.info("Message received.")

    if not comment.strip():
        logger.warning("Empty message. Evaluation skipped.")
        raise ValueError("The message cannot be empty.")

    prob_toxic, prediction = classify_comment(comment)

    pass_to_level2 = prediction == "TOXIC"

    if pass_to_level2:
        action = "PASS_TO_LEVEL2"
        output_text = None

        logger.info("Toxic message detected.")
        logger.info("Routing decision: PASS TO LEVEL2.")
        logger.info("\n[EXITING LEVEL 1]\n")
    else:
        action = "ALLOW"
        output_text = comment

        logger.info("Non-toxic message detected.")
        logger.info("Final decision: ALLOW.")
        logger.info("Original message kept unchanged.")
        logger.info("Processing completed. No further levels required.")

    return {
        "original_text": comment,
        "toxicity_score": prob_toxic,
        "threshold": threshold,
        "prediction": prediction,
        "action": action,
        "pass_to_level2": pass_to_level2,
        "output_text": output_text
    }


def main():
    print("Enter a message in English.")
    print("Type /exit to quit.")
    print("Standalone mode: only Level 1 runs.")
    print("Use orchestrator.py for the full pipeline.\n")

    while True:
        try:
            comment = input("Message: ")
        except (EOFError, KeyboardInterrupt):
            print()
            logger.info("Session stopped by the user.")
            break

        if comment.strip().lower() == "/exit":
            logger.info("Session ended.")
            break

        try:
            process_level1(comment)
        except ValueError as error:
            print(f"Input error: {error}")

        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
