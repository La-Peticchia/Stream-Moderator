import os
import logging


# Use cached Hugging Face files without contacting the Hub.
# Level 3 loads its models from the Hub by name, so on a machine
# where they are not cached yet, run once with HF_HUB_OFFLINE=0.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def initialize_pipeline():
    logger.info("[INITIALIZATION]")
    logger.info("Loading Level 1.")

    # Importing classify loads its local classifier.
    from classify import process_level1

    logger.info("Level 1 ready.")
    logger.info("Loading Level 2.")

    from regression import load_level2, process_level2

    load_level2()

    logger.info("Level 2 ready.")
    logger.info("Loading Level 3.")

    from level3 import load_level3, process_level3

    load_level3()

    logger.info("Level 3 ready.")
    logger.info("All pipeline models are loaded.")
    logger.info("[INITIALIZATION COMPLETE]\n")

    return process_level1, process_level2, process_level3


def process_message(
    message,
    process_level1,
    process_level2,
    process_level3
):
    level1_result = process_level1(message)

    if not level1_result["pass_to_level2"]:
        return {
            "action": level1_result["action"],
            "output_text": level1_result["output_text"]
        }

    level2_result = process_level2(
        level1_result["original_text"]
    )

    if not level2_result["pass_to_level3"]:
        return {
            "action": level2_result["action"],
            "output_text": None
        }

    level3_result = process_level3(
        level2_result["original_text"]
    )

    return {
        "action": level3_result["action"],
        "output_text": level3_result["output_text"]
    }


def main():
    process_level1, process_level2, process_level3 = (
        initialize_pipeline()
    )

    print("Enter a message in English.")
    print("Type /exit to quit.")
    print("Pipeline mode: Level 1 -> Level 2 -> Level 3.\n")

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

        if not message.strip():
            print("Input error: The message cannot be empty.\n")
            continue

        result = process_message(
            message,
            process_level1,
            process_level2,
            process_level3
        )

        print("\nPIPELINE RESULT")
        print("Action:", result["action"])

        if result["output_text"] is not None:
            print("Output message:", result["output_text"])
        else:
            print("No message will be published.")

        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()