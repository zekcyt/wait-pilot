| Location     | Description                     | Link                                                                                             |
|--------------|---------------------------------|--------------------------------------------------------------------------------------------------|
| GitHub       | Code, Data, Preregs, decisions | https://github.com/zekcyt/wait-pilot                                      |
| Google Docs  | Paper draft                     | https://docs.google.com/document/d/11Jt1lnb-IgHGP_uFhjyfHVoC4j_dLsopbF9doPSqDCg/edit?usp=sharing |
| Google Drive | Organization of Docs            | https://drive.google.com/drive/folders/1daVu0iCOdzMr6zL2U1MVWc_WfYgM4b0L?usp=sharing             |

# wait-pilot

A pilot study on what happens to the reasoning sequence of a reasoning model when its "Wait"-style re-evaluation tokens are prohibited during response generation.

**Question:** reasoning models like DeepSeek-R1-Distill-Llama-8B often interrupt themselves
with "Wait", "Hmm" or "Actually" and re-check their work. If those tokens are suppressed at
decoding time, does the model stop re-checking, re-check with different words, or recover
from errors less often?

Status: This pipeline was generated and fine-tuned on a consumer-grade GPU. The main experiment (full precision, rented GPU, large token budget) is yet to be conducted.
## How it works

Each MATH-500 problem is solved under two conditions with the same random seed:

| Condition | What happens |
|---|---|
| `baseline` | normal sampling |
| `suppress` | the logits of every marker token (`Wait`, ` wait`, `Hmm`, `Actually`, ...) are set to -inf |

The sole and primary difference between the two variations is the use of a suppression mechanism. Sampling (with a temperature of 0.6 and a top-p of 0.95) is executed in a single module: forbidden options are filtered out first, followed immediately by the selection of the final value.

`--suppress-from paragraph` flag does not apply to the first paragraph. As a result, both runs begin identically with the model’s standard opening phrase ("Hmm, let me think about how to approach this."), only diverging at the first marker located further into the text.

The results of each run are saved as an individual JSON string containing:

1. The original text of the model’s response;

2. The predicted and correct answers;

3. A flag indicating whether the response was truncated;

4. The number of markers and replacement phrases.

## Files

| File | Purpose |
|---|---|
| `pilot.py` | local (Hugging Face) experiment; writes records to a `.jsonl` file |
| `common.py` | shared settings, marker ban (incl. split spellings like "H"+"mmm"), fork detection |
| `grading.py` | answer grading: every box in the final section, sets vs ordered tuples, math-verify |
| `regrade.py` | regrades any records file offline with `grading.py` |
| `cloud_generate.py` | vLLM main run: baselines, branches (free / banned arms, ban windows), smoke test |
| `probes.py` | forced-answer probes: fork state s, threshold check, probes along branches |
| `summarize.py` | accuracy, truncation, marker counts, paired comparison, leak check |
| `inspect_records.py` | readable side-by-side view of each problem for manual review |
| `smoke_test.py` | one-prompt check that the model loads and generates |
| `save_4bit.py` | saves a pre-quantized 4-bit copy of the model (low-memory local loading) |

## Setup

Python 3.11 or 3.12. Install PyTorch first, using the CUDA build for your machine
(copy the command from https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
```

Download the model once (about 16 GB, MIT licensed, no gating):

```bash
hf download deepseek-ai/DeepSeek-R1-Distill-Llama-8B
```

### Local, 8 GB GPU (4-bit)

Loading the full original model and then compressing it at runtime typically consumes a large amount of RAM. To avoid this, you should save a more lightweight 4-bit version once and use that instead: 
```bash
python save_4bit.py
python pilot.py --model F:/models/r1-distill-llama-8b-nf4 --limit 5
```

Edit `DST` in `save_4bit.py` to choose where the copy goes. Local runs are for checking the
pipeline. Use full precision for real numbers.

### Cloud main run (vLLM, BF16, A100 80GB)

The main run follows the design doc and `docs/preregistration.md`. On the pod:

```bash
python -m pip install -r requirements-cloud.txt
python cloud_generate.py smoke                         # must print SMOKE TEST PASSED

# threshold pilot batch: baselines + fork probes only, no branches
python cloud_generate.py baseline --limit 100 --stratify --seeds 0 --out runs/pilot_baselines.jsonl
python probes.py forks --baselines runs/pilot_baselines.jsonl --out runs/pilot_forks.jsonl
python probes.py threshold runs/pilot_forks.jsonl      # fork counts per group, no effects

# after locking the threshold and tagging preregistration v2:
python cloud_generate.py baseline --seeds 0,1 --out runs/baselines.jsonl
python probes.py forks --baselines runs/baselines.jsonl --out runs/forks.jsonl
python cloud_generate.py branch --forks runs/forks.jsonl --baselines runs/baselines.jsonl --out runs/branches.jsonl
python probes.py branch --branches runs/branches.jsonl --forks runs/forks.jsonl --baselines runs/baselines.jsonl --out runs/branch_probes.jsonl
```

Each stage generates a continuation, picking up exactly where the previous one left off. Every record stores token IDs, which allows for the precise reconstruction of prefixes for branching. Furthermore, before execution, each command performs a "greedy" check against any active bans; if these bans would have no impact, the process is halted immediately. The `--ban-impl ids` parameter—which is the default—passes strict blocking rules to vLLM in the form of specific token sequences, whereas the fallback mode, `--ban-impl words`, may occasionally overlook certain ways in which words are tokenized.

## Usage

```bash
# check which token IDs will be banned (tokenizer only, no GPU)
python pilot.py --scan-markers

# example calibration run: hard problems, 2 seeds, opening paragraph left alone
python pilot.py --model <model> --levels 4,5 --limit 15 --seeds 0,1 \
    --suppress-from paragraph --out outputs/calib_l45_para.jsonl

python summarize.py outputs/calib_l45_para.jsonl --show-leaks
python inspect_records.py outputs/calib_l45_para.jsonl > review.txt
```

| Option | Meaning |
|---|---|
| `--model` | model name or local path (a pre-quantized folder is detected automatically) |
| `--quantize` | `4bit`, `8bit` or `none` (default) |
| `--limit` | number of problems (fixed shuffle, so small runs are prefixes of larger ones) |
| `--levels` | only these MATH difficulty levels, e.g. `4,5` |
| `--seeds` | comma-separated seeds; every problem is run once per seed and condition |
| `--max-new-tokens` | generation cap; runs that hit it are marked `truncated` |
| `--suppress-from` | `start` or `paragraph` |
| `--out` | output file. Re-running the same command resumes and skips finished runs |

You can include results obtained under identical conditions—that is, using the same model, the same text length constraint, and the same `--suppress-from` parameters—in a single results file. The `pilot.py` script simply does not allow mixing different settings within one file.

## Reading the results

- `acc` typically treats truncated (incomplete) responses as incorrect, whereas `acc_fin` calculates accuracy based only on responses that the model has completed in full. Since truncated responses lack a final result, it is only appropriate to evaluate the model’s accuracy using complete runs.
- Since truncated responses lack a final result, it is only appropriate to evaluate the model’s accuracy using complete runs.
- `substitute_counts` tracks substitute phrases—such as "Alternatively" or "Let me check"—to determine whether the model is attempting to "cheat" by re-evaluating its reasoning using different wording after the use of specific markers has been prohibited.
- The `grading.py` script extracts everything enclosed within `\boxed{}` tags from the final block of the response. If the correct answer consists of a list of numbers separated by commas (e.g., -2, 1), their order does not matter; the system will count `\boxed{1}, \boxed{-2}` as correct. However, if the answer is presented in parentheses—such as coordinates like `(3, \frac{\pi}{2})`—the specific order is significant. To recognize that different mathematical notations can represent the same value (e.g., 0.5 and 1/2), the program employs the `math-verify` tool. Furthermore, if you have retained older results obtained prior to the implementation of this verification logic, you can re-evaluate them using `regrade.py`.

## Notes on local runs

Complex tasks require the model to engage in extended reasoning—a process that a standard 8GB graphics card simply cannot handle. After approximately 3,000 tokens, the generation speed drops sharply, often causing tasks to be cut off mid-sentence. Simpler tasks, by contrast, are typically completed within 1–3 minutes. Consequently, for the sake of accurate statistics and reporting, final figures must be generated using a model running at full precision and with a high token limit.

## Status of the cloud code

`cloud_generate.py` and `probes.py` were dry-run locally with a fake engine (no vLLM on
Windows). The smoke test on the pod is the real check.
