# Stream Moderator

Stream Moderator moderates English live-stream chat one message at a time: each message is allowed, rewritten into a non-toxic form, or deleted, and every decision comes with the scores that produced it. We rewrite instead of only deleting because a hostile message can still carry a request or an argument worth keeping in a milder form.

The project includes two demos built on the same pipeline: a simulated chat with a fine-tuned hostile viewer, and local moderation of a live Twitch chat.

Content warning: the data, the examples and the simulated hostile viewer contain offensive language.

## How it works

Messages go through up to three levels, and each level only sees what the previous one could not settle:

| Level | Model | Rule | Action |
|---|---|---|---|
| L1, toxicity | RoBERTa-base fine-tuned on Jigsaw | toxicity score < 0.9684 | `ALLOW` |
| L2, severity | RoBERTa-base regression fine-tuned on Measuring Hate Speech | severity score ≥ 0.5 | `DELETE` |
| L3, rewriting | `s-nlp/bart-base-detox` | rewrite is non-empty and its residual toxicity < 0.7 | `REWRITE`, otherwise `DELETE` |

**L1 threshold:** 0.9684 is the value that maximizes toxic-class F1 on the validation split, chosen after training and then fixed for the test set.

**L2 threshold:** 0.5 is the project's severity policy. A validation sweep suggested ~0.40, but on the test split it gives the same DELETE F1 as 0.5 (0.70), so we kept 0.5.

**L3 validation:** the rewrite is scored by `s-nlp/roberta_toxicity_classifier`; a rewrite still above 0.7 is deleted instead of published. We also tried a grammatical acceptability gate (`textattack/roberta-base-CoLA`, threshold 0.5) and dropped it, because chat messages can be appropriate despite fragments, abbreviations and emotes. The pipeline still computes and logs that score, but it no longer decides anything.

L1 runs on CPU, while L2 and L3 use CUDA when available.

## Demos

Both demos run in `Stream_Moderator.ipynb` and show the original chat next to the moderated one, together with the decision and the scores of every message. They share the moderation models, so the notebook allows one run at a time.

**Chat simulation:** five Gemini-driven viewers with different personas react to scripted stream events, and a sixth viewer, `salty_gremlin`, is the hostile one. Its lines come from Qwen3-4B-Instruct with our LoRA adapter, prompted with the toxic chat mood it was trained on: we sample two continuations, score the candidate lines with `unitary/toxic-bert` and post the most hostile one. If no usable candidate is left, the line is drawn from `data/toxic_pool.parquet`. Moderated messages feed back into the conversation, so the two panels are two views of one chat, not two independent runs.

**Live Twitch chat:** the notebook joins a channel anonymously over IRC, read-only, and moderates the incoming messages locally; nothing is sent to Twitch. A 50-message queue drops the oldest waiting message when moderation falls behind, and the panels keep the latest 200 processed messages.

## Results

All numbers come from held-out test splits that were evaluated once. `Level_baselines.ipynb` rebuilds the training splits with seed 42 and recomputes them.

**L1, Jigsaw test split (n = 23,936).** Precision, recall and F1 refer to the toxic class.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority class | 0.8983 | 0.0000 | 0.0000 | 0.0000 |
| Naive Bayes, tf-idf | 0.9455 | 0.7579 | 0.6816 | 0.7177 |
| RoBERTa | 0.9658 | **0.8285** | **0.8373** | **0.8329** |

The majority baseline reaches ~90% accuracy while detecting no toxic message at all, which is why we rank models by toxic-class F1. RoBERTa raises it from 0.72 to 0.83, mostly through recall: it misses 396 of the 2,434 toxic comments against 775 for Naive Bayes.

**L2, Measuring Hate Speech test split (n = 5,935).**

| Model | MAE | RMSE |
|---|---|---|
| Training mean | 1.6876 | 2.0985 |
| RoBERTa | **0.9230** | **1.2099** |

RoBERTa cuts the RMSE of the constant baseline from 2.10 to 1.21. Cutting both scores at 0.5 turns them into the routing decision: the DELETE F1 is 0.70 for RoBERTa against 0.62 for a Naive Bayes classifier trained on the same converted labels, and the gap is mostly in precision (0.69 vs 0.55).

**Processing time.** On 100 messages from a live Twitch channel, on a Colab T4, moderation took 112 ms per message on average (median 106 ms, 95th percentile 185 ms), i.e. about nine messages per second. Most messages stopped at L1, so this mainly measures the early-exit path; rewrites were too rare to time separately.

These are component results: they show that the trained models beat simple baselines and that the pipeline keeps up with the chat rate we observed, but moderation quality on live chat is not measured, since that would need annotated chat messages.

## Repository structure

| Path | Content |
|---|---|
| `Stream_Moderator.ipynb` | main notebook: chat simulation and live Twitch moderation |
| `Stream_Mod_eval.ipynb` | Twitch interface with processing-time statistics, used for the timing results |
| `Level_baselines.ipynb` | L1 and L2 test evaluation against the baselines |
| `pipeline/orchestrator.py` | full L1, L2, L3 pipeline, also usable from the command line |
| `pipeline/classify.py`, `regression.py`, `level3.py` | the three levels |
| `pipeline/rewriter.py`, `validate_rewrite.py`, `fluency_check.py` | L3 rewriting, residual toxicity check and acceptability score |
| `pipeline/jigsaw-toxic-classifier/` | L1 model: config, tokenizer and `decision_threshold.json` |
| `pipeline/measuring-hate-speech-level2-model/` | L2 model: config, tokenizer and `decision_threshold.json` |
| `lora_adapter/` | LoRA adapter config, tokenizer and chat template for the hostile viewer |
| `data/toxic_pool.parquet` | 3,058 hostile TwitchChat lines with their `unitary/toxic-bert` scores |

## Setup

### Model weights

The three weight files (127 to 499 MB) are above GitHub's 100 MB file limit, so they are hosted on [Google Drive](https://drive.google.com/drive/folders/1NikplhvjCd8sE4OkYzOWNo_LPHVoRVsw) instead. The Drive folder mirrors this repository, and each file goes here:

| File | Destination |
|---|---|
| `model.safetensors` from `pipeline/jigsaw-toxic-classifier` | `pipeline/jigsaw-toxic-classifier/` |
| `model.safetensors` from `pipeline/measuring-hate-speech-level2-model` | `pipeline/measuring-hate-speech-level2-model/` |
| `adapter_model.safetensors` | `lora_adapter/` |

### Google Colab

The demos need a GPU runtime: the hostile viewer loads Qwen3-4B in 4-bit, which requires CUDA. We tested everything on a T4.

1. Put the project and the weights in My Drive by running this in any Colab notebook:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")

   P = "/content/drive/MyDrive/Stream-Moderator"
   !git clone https://github.com/La-Peticchia/Stream-Moderator {P}
   !pip install -q -U gdown
   !gdown 1Wc6wdTU7Ys-3PRjTgvfUmJd2sZtGFLqE -O {P}/pipeline/jigsaw-toxic-classifier/model.safetensors
   !gdown 1oe5djk8Tat0LYmKJXEJWPX1CKP1AAXrF -O {P}/pipeline/measuring-hate-speech-level2-model/model.safetensors
   !gdown 1KUA9APpF7EqHQCTZ3JWwdRN5Is9Vq4Rv -O {P}/lora_adapter/adapter_model.safetensors
   ```

   The notebooks look for the project in `MyDrive/Stream-Moderator`; for a different folder name, change `PROJECT_FOLDER` in their paths cell.

2. Add a Gemini API key to Colab Secrets, under the key icon in the sidebar, as `GEMINI_API_KEY` and enable notebook access. Only the simulated viewers use Gemini, but the first cell of the notebook checks for the key, so it is needed for the Twitch demo too.

3. Open `Stream_Moderator.ipynb` from Drive with Colab and run the cells in order. The notebook installs its own extra packages (`google-genai`, `unsloth`, `gradio` 6.x, `websockets`), and the first run takes ~5 minutes or more because the Hugging Face models are downloaded.

Both demos open through a public Gradio share link. Setting `DEMO_USER` and `DEMO_PASSWORD` in Colab Secrets puts a login on the simulation link, so nobody else can spend the GPU and the Gemini quota; the Twitch link has no login.

### Local command line

The pipeline also runs without the demos, e.g. to try single messages:

```bash
git clone https://github.com/La-Peticchia/Stream-Moderator
cd Stream-Moderator
pip install -r pipeline/requirements.txt gdown
gdown 1Wc6wdTU7Ys-3PRjTgvfUmJd2sZtGFLqE -O pipeline/jigsaw-toxic-classifier/model.safetensors
gdown 1oe5djk8Tat0LYmKJXEJWPX1CKP1AAXrF -O pipeline/measuring-hate-speech-level2-model/model.safetensors
gdown 1KUA9APpF7EqHQCTZ3JWwdRN5Is9Vq4Rv -O lora_adapter/adapter_model.safetensors

cd pipeline
HF_HUB_OFFLINE=0 python orchestrator.py
```

`orchestrator.py` works offline by default to skip network checks, so the first run needs `HF_HUB_OFFLINE=0` to download the three L3 models from the Hugging Face Hub (on Windows PowerShell: `$env:HF_HUB_OFFLINE = "0"` before the command); later runs need only `python orchestrator.py`.

Each level can also run on its own with `python classify.py`, `python regression.py` or `python validate_rewrite.py`.

## Training

The weights come from three training notebooks that are not part of this repository:

- **L1:** RoBERTa-base on the Jigsaw training CSV, split 70/15/15 with stratification; only the training split was balanced by undersampling (22,714 examples), so validation and test keep the real class ratio. Learning rate 5e-6, picked among three by validation F1, 3 epochs.
- **L2:** RoBERTa-base regression on the comment-level `hate_speech_score` of Measuring Hate Speech (39,565 comments), split with groups on normalized text so identical texts never cross splits. Learning rate 2e-5, 3 epochs, checkpoint chosen by validation RMSE.
- **Hostile viewer:** QLoRA on Qwen3-4B-Instruct-2507 in 4-bit (rank 16, alpha 32), one epoch on 19,070 TwitchChat examples, each pairing 10 messages of context with the reaction that followed. Instead of filtering toxic data out, every example got a mood tag (clean, crude or toxic) computed from `unitary/toxic-bert` scores, which is what lets the demo ask for the toxic mood.

## Limitations

- Moderation sees one message at a time, so it cannot resolve sarcasm, quotes or relationships between viewers that depend on the conversation.
- Inputs longer than 256 tokens are truncated, so content beyond that limit is ignored.
- Residual toxicity says nothing about meaning: a rewrite can pass the check and still lose the original content, since there is no semantic-similarity gate.
- The hostile viewer is biased toward high toxicity scores on purpose, so it exercises the intervention paths but says nothing about how common toxicity is in real chats; its pool labels also inherit the errors of `unitary/toxic-bert`.

## Data and models

| Resource | Used for | License |
|---|---|---|
| [Jigsaw Toxic Comment Classification Challenge](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge) (Jigsaw, 2018) | L1 training | CC0; comment text from Wikipedia under CC BY-SA 3.0 |
| [Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) (Sachdeva et al., 2022) | L2 training | CC BY 4.0 |
| [TwitchChat](https://osf.io/39ev7) (Ringer et al., 2020) | LoRA training, `data/toxic_pool.parquet` | CC BY 4.0 |
| [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) (Liu et al., 2019) | base of L1 and L2 | MIT |
| [s-nlp/bart-base-detox](https://huggingface.co/s-nlp/bart-base-detox) (Logacheva et al., 2022) | L3 rewriter | OpenRAIL++ |
| [s-nlp/roberta_toxicity_classifier](https://huggingface.co/s-nlp/roberta_toxicity_classifier) (Logacheva et al., 2022) | L3 residual toxicity | OpenRAIL++ |
| [textattack/roberta-base-CoLA](https://huggingface.co/textattack/roberta-base-CoLA) | acceptability score, logged only | not stated on the model card |
| [unitary/toxic-bert](https://huggingface.co/unitary/toxic-bert) (Detoxify) | scoring TwitchChat lines and hostile-viewer candidates | Apache 2.0 |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [4-bit Unsloth build](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit) | hostile viewer base model | Apache 2.0 |
| Google Gemini API | simulated viewers | Gemini API terms |

`data/toxic_pool.parquet` is derived from TwitchChat, whose released lines are lowercased and have hashed usernames: we mapped the hashed mentions to `@streamer` and `@user`, restored the casing of common emotes, scored the lines with `unitary/toxic-bert` and kept those above 0.5 for `insult`, `identity_hate` or `severe_toxic`.

## References

- Jigsaw. 2018. Toxic Comment Classification Challenge. Kaggle.
- Warstadt, Singh and Bowman. 2019. Neural Network Acceptability Judgments. TACL.
- Liu et al. 2019. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Lewis et al. 2020. BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. ACL.
- Ringer, Nicolaou and Walker. 2020. TwitchChat: A Dataset for Exploring Livestream Chat. AIIDE.
- Hanu and Unitary team. 2020. Detoxify. GitHub, https://github.com/unitaryai/detoxify.
- Logacheva et al. 2022. ParaDetox: Detoxification with Parallel Data. ACL.
- Sachdeva et al. 2022. The Measuring Hate Speech Corpus: Leveraging Rasch Measurement Theory for Data Perspectivism. NLPerspectives @ LREC.
- Hu et al. 2022. LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS.
- Qwen Team. 2025. Qwen3 Technical Report. arXiv:2505.09388.

## License

The code and notebooks are released under the [MIT License](LICENSE). The datasets and models listed above keep their own licenses.

## Authors

Massimiliano Bolognini and Giacomo Calcaterra, Natural Language Processing course project at Reykjavik University.
