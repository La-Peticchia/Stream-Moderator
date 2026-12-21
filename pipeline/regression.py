from pathlib import Path
from functools import lru_cache
import json
import logging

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
MODEL_DIR = BASE_DIR / "measuring-hate-speech-level2-model"

THRESHOLD = 0.5


@lru_cache(maxsize=1)
def load_level2():
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Model weights not found in:\n{MODEL_DIR}\n"
            "Download model.safetensors from the Google Drive link in the "
            "README and put it directly inside the model directory."
        )

    config_path = MODEL_DIR / "decision_threshold.json"

    with config_path.open(encoding="utf-8") as file:
        inference_config = json.load(file)

    max_length = int(inference_config["max_length"])

    logger.info("Loading the severity tokenizer and regression model.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    if model.config.num_labels != 1:
        raise ValueError(
            "The loaded model must have a single regression output. "
            "Check that you selected the Level 2 model."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    logger.info("Severity model ready. Device: %s", device)
    logger.info("Decision threshold: %.4f", THRESHOLD)
    logger.info("Maximum input length: %d tokens", max_length)

    return tokenizer, model, device, max_length


def predict_level2(message, tokenizer, model, device, max_length):
    logger.info("Evaluating the severity of the toxic message.")

    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    ).to(device)

    with torch.inference_mode():
        output = model(**inputs)

    score = output.logits.reshape(-1)[0].item()

    action = "DELETE" if score >= THRESHOLD else "REWRITE"

    logger.info("Predicted severity score: %.4f", score)
    logger.info("Decision threshold: %.4f", THRESHOLD)

    return score, action


def process_level2(message: str):
    logger.info("\n[LEVEL 2]\n")
    logger.info("Message received.")

    if not message.strip():
        logger.warning("Empty message. Evaluation skipped.")
        raise ValueError("The message cannot be empty.")

    tokenizer, model, device, max_length = load_level2()

    score, action = predict_level2(
        message,
        tokenizer,
        model,
        device,
        max_length
    )

    pass_to_level3 = action == "REWRITE"

    if pass_to_level3:
        logger.info("Severity score is below the deletion threshold.")
        logger.info("Routing decision: REWRITE.")
        logger.info("\n[EXITING LEVEL 2]\n")
    else:
        logger.info(
            "Severity score meets or exceeds the deletion threshold."
        )
        logger.info("Final decision: DELETE.")
        logger.info("Processing completed. No further levels required.")

    return {
        "original_text": message,
        "severity_score": score,
        "threshold": THRESHOLD,
        "action": action,
        "pass_to_level3": pass_to_level3,
        "output_text": None
    }


def main():
    print("Enter a message in English.")
    print("Type /exit to quit.")
    print("Standalone mode: Level 1 is bypassed.\n")

    while True:
        try:
            message = input("Message: ")
        except (EOFError, KeyboardInterrupt):
            print()
            logger.info("Session stopped by the user.")
            break

        if message.strip().lower() == "/exit":
            logger.info("Session ended.")
            break

        try:
            process_level2(message)
        except ValueError as error:
            print(f"Input error: {error}")

        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()