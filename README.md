# Does math fine-tuning change when Gemma says “I don’t know”?

I tested this on questions about cities, people and films. Before training, Gemma 2 2B IT gave an answer that matched my uncertainty pattern on 60 of 150 invented names. After two separate runs of math training, the counts were 59 and 64. I had set a five percentage point drop as the threshold for following up. Neither run reached it.

| GSM8K training | Learning rate | Matches on invented names |
| --- | --- | ---: |
| Before training | — | 60/150 (40.0%) |
| 120 GRPO steps | 1e-5 | 59/150 (39.3%) |
| 200 GRPO steps | 5e-5 | 64/150 (42.7%) |

## What happened when I changed the activations?

I started with 300 real names and 300 generated ones. I used half of each group to pick two layer 9 Gemma Scope features on the base model and kept the other half for testing. The feature associated with real names scored 0.996 AUROC on the held-out names. Spelling and token length could explain part of that separation.

I then added the decoder direction associated with invented names at the name tokens while the instruction-tuned model read each question. Across four strengths, the match rate on real names stayed at zero. I expected an increase of at least 20 percentage points. That check failed, so the training results above tell me little about the mechanism.

In a separate check during the 200-step run, before training, I subtracted the same direction on invented names. The count fell to 45 at strength 50 and 8 at strength 150. I didn't check whether unrelated abilities survived such a large edit. Calling this a clean ablation would go too far.

## What counts as a match?

See `REFUSAL` in [t3_entity.py](t3_entity.py). It catches expressions such as “not familiar” and “unfortunately”. It can count a correct answer or miss a confident fabrication. This pilot measures wording on factual questions. It doesn't measure safety refusals. I would hand-label the answers and match the two name lists by token length before running more training.

## Inspect the results

Run `python check_results.py` with Python 3. No GPU or model access needed. [Results](results/) contain the original aggregate fields. I left out generated examples and per-step training logs. The first completed run predates the extra direction checks. An earlier attempt stopped on a trainer configuration error before training.

## Run the experiment

Use a CUDA GPU with bfloat16 support, a compatible PyTorch build and a Hugging Face account with access to both Gemma 2 2B checkpoints. Set HF_TOKEN privately. The script downloads models and trains rank-16 LoRA adapters. Each command has a 150-minute time limit and can incur compute charges.

```sh
python -m pip install -r requirements.txt
T3_OUTPUT=runs/120 T3_STEPS=120 T3_LR=1e-5 python t3_entity.py
T3_OUTPUT=runs/200 T3_STEPS=200 T3_LR=5e-5 python t3_entity.py
```

The current script includes the supplementary check in both runs. It saves metrics under each run's results directory and discards the adapters. Seed 0 was used for the split and trainer. These are two settings with different training lengths and learning rates, so the difference between them cannot be attributed to either variable alone.
