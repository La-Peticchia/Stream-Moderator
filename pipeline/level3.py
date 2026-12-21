import logging
from functools import lru_cache


logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger(__name__)

# When False, the fluency score is still computed and logged,
# but a low score no longer deletes the rewrite.
FLUENCY_CHECK_ENABLED = False


@lru_cache(maxsize=1)
def load_level3():
    logger.info("Loading the rewriter and validation models.")

    # Import here to load these components only when Level 3 is needed.
    from rewriter import detoxify

    from validate_rewrite import (
        load_toxicity_model,
        check_residual_toxicity
    )

    from fluency_check import (
        load_fluency_model,
        check_fluency
    )

    toxicity_tokenizer, toxicity_model, toxicity_device = (
        load_toxicity_model()
    )

    fluency_tokenizer, fluency_model, fluency_device = (
        load_fluency_model()
    )

    logger.info("Level 3 models ready.")

    return {
        "rewrite": detoxify,
        "check_toxicity": check_residual_toxicity,
        "check_fluency": check_fluency,
        "toxicity_tokenizer": toxicity_tokenizer,
        "toxicity_model": toxicity_model,
        "toxicity_device": toxicity_device,
        "fluency_tokenizer": fluency_tokenizer,
        "fluency_model": fluency_model,
        "fluency_device": fluency_device
    }


def process_level3(message: str):
    logger.info("\n[LEVEL 3]\n")
    logger.info("Message received.")

    if not message.strip():
        logger.warning("Empty message. Evaluation skipped.")
        raise ValueError("The message cannot be empty.")

    components = load_level3()

    logger.info("Generating a non-toxic rewrite.")

    rewritten = components["rewrite"](message)

    logger.info("Rewrite generated: %s", rewritten)

    result = {
        "original_text": message,
        "rewrite": rewritten,
        "residual_toxicity": None,
        "fluency_score": None,
        "action": "DELETE",
        "output_text": None,
        "reason": ""
    }

    if not rewritten.strip():
        result["reason"] = "The generated rewrite is empty."

        logger.info("Rewrite rejected: empty output.")
        logger.info("Final decision: DELETE.")
        logger.info("Processing completed.")
        logger.info("\n[EXITING LEVEL 3]\n")

        return result

    logger.info("Checking residual toxicity.")

    residual = components["check_toxicity"](
        rewritten,
        components["toxicity_tokenizer"],
        components["toxicity_model"],
        components["toxicity_device"]
    )

    result["residual_toxicity"] = residual["toxicity_score"]

    logger.info(
        "Residual toxicity score: %.4f",
        result["residual_toxicity"]
    )

    if not residual["passed"]:
        result["reason"] = "The rewrite failed the toxicity check."

        logger.info("Rewrite rejected: residual toxicity detected.")
        logger.info("Final decision: DELETE.")
        logger.info("Processing completed.")
        logger.info("\n[EXITING LEVEL 3]\n")

        return result

    logger.info("Residual toxicity check passed.")
    logger.info("Evaluating the fluency of the rewrite.")

    fluency = components["check_fluency"](
        rewritten,
        components["fluency_tokenizer"],
        components["fluency_model"],
        components["fluency_device"]
    )

    result["fluency_score"] = fluency["acceptable_score"]

    if result["fluency_score"] is not None:
        logger.info(
            "Fluency score: %.4f",
            result["fluency_score"]
        )
    else:
        logger.info("Fluency score unavailable.")

    if not fluency["passed"] and not FLUENCY_CHECK_ENABLED:
        logger.info(
            "Fluency check disabled: ignoring the result (%s).",
            fluency["reason"]
        )

    elif not fluency["passed"]:
        result["action"] = "DELETE"
        result["output_text"] = None
        result["reason"] = (
                "The rewrite failed the fluency check: "
                + fluency["reason"]
        )

        logger.info(
            "Rewrite rejected: %s",
            fluency["reason"]
        )
        logger.info("Final decision: DELETE.")
        logger.info("Processing completed.")
        logger.info("\n[EXITING LEVEL 3]\n")

        return result

    else:
        logger.info("Fluency check passed.")

    result["action"] = "REWRITE"
    result["output_text"] = rewritten
    result["reason"] = (
        "The rewrite is non-empty and passed both "
        "the toxicity and fluency checks."
        if FLUENCY_CHECK_ENABLED
        else "The rewrite is non-empty and passed the toxicity check "
             "(fluency check disabled)."
    )

    logger.info("Final decision: REWRITE.")
    logger.info("Output message: %s", rewritten)
    logger.info("Processing completed.")
    logger.info("\n[EXITING LEVEL 3]\n")

    return result
