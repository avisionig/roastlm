# RoastLM: adapting a 1B LLM to label Kazakh/Russian Kaspi reviews

DSSC5113 final project, closest to **Option C** ("What is the cheapest way to adapt a small LLM?").
Deviations from Option C are listed honestly in [Deviations](#deviations-from-option-c).

**Research question.** Does LoRA fine-tuning of a ≤1.5B open model (gemma-3-1b-it) beat few-shot prompting
of the same model at turning a Kazakh/Russian product review into a structured JSON label, and does removing
the model's refusal behaviour first (Heretic abliteration) change that?

**Hypothesis.** LoRA (rank chosen on val) beats 5-shot prompting by a wide margin on our own hand-checked test
set; Heretic has no effect on this benign task. *(Note: the repository had no commits before the experiments,
so this hypothesis is not time-stamped by git; see [Test-set integrity](#test-set-integrity).)*

## Task

Input: product name + review text from Kaspi.kz (the star rating is never shown to the model).
Output, one JSON line:

```json
{"is_complaint": true, "category": ["доставка"], "target": ["курьер"], "language": "ru", "reply": "..."}
```

| Field | Allowed values (fixed before training, `src/roastlm/schema.py`) |
|---|---|
| `is_complaint` | `true` / `false` |
| `category` | list from `доставка`, `качество`, `цена`, `обслуживание`, `прочее` (`прочее` only alone) |
| `target` | list from `курьер`, `продавец`, `товар`, `прочее` (`прочее` only alone) |
| `language` | `ru`, `kk` |
| `reply` | complaint → one short absurd joke without insults; otherwise one polite sentence (not scored by exact match) |

Normalisation (same for every setup, `parse_output` in `src/roastlm/student.py`): first JSON object in the output
is parsed; lists are put in canonical order; an extra `прочее` next to a real class is dropped; any other invalid
value or missing/empty field ⇒ the whole output is invalid and scores 0 on all four fields.

## Quick start: inference demo (one command)

```bash
uv sync                      # or: pip install -r requirements.txt  (Python 3.12)
huggingface-cli login        # gemma-3-1b-it is gated: accept the licence on its HF page first
python scripts/demo.py --text "Молоко прокисшее, привезли на день позже" --product "Молоко 3,2%, 1 л"
```

Without `--text` it runs on three built-in examples. Works on CUDA, Apple MPS or CPU.
The LoRA adapter is read from `--adapter` (default `runs/lora/L0plus_r16_s0`, or a Hugging Face repo id).

**Trained weights:** [huggingface.co/avisionig/roastlm-gemma3-1b-lora](https://huggingface.co/avisionig/roastlm-gemma3-1b-lora)
(use with `--adapter avisionig/roastlm-gemma3-1b-lora`)
(main model L0, seed 0; LoRA rank 16 on `google/gemma-3-1b-it` @ `dcc83ea8`, 13.0 M trainable parameters).

## Repository map

| Path | What |
|---|---|
| `src/roastlm/` | library: schema, split, prompt/parse/score (`student.py`), model loading and generation (`modeling.py`), Option C metrics (`option_c.py`), run log, SAE analysis |
| `scripts/` | collection, labelling UIs, split, training (`train_lora.py`, `train_dpo.py`), evaluation (`evaluate.py`), metrics (`option_c_metrics.py`), demo |
| `prompts/` | `label.txt` labelling instruction (= labelling rules), `student.txt` model instruction, `judge.txt` |
| `configs/heretic_1b.toml` | Heretic abliteration config |
| `data/split/` | frozen split: `train`, `val`, `test_seen`, `test_unseen`, `test_new`, `unused` (raw reviews) |
| `data/labels/test.jsonl`, `test_new.jsonl` | hand-checked gold labels of the test sets |
| `data/dataset_plus/` | training/validation set of the main model (631 / 111) |
| `runs/experiments.csv` | log of **every** run (250 rows, failed ones included): command, config, metrics, duration |
| `runs/gen/<run>/{val,test,test_new}.jsonl` | saved predictions (raw output, parsed prediction, gold) for every reported number |
| `runs/option_c_metrics.json` | Option C table + bootstrap CIs computed from the saved predictions |
| `tests/` | 150+ unit tests (`python -m pytest -q`) |

## Data

| Part | Reviews | Source |
|---|---|---|
| Train (`dataset_plus`) | 631 | 470 Kaspi, 87 KazSAnDRA (real Kazakh reviews, CC BY 4.0), 74 **synthetic** (`"source": "synthetic"`) |
| Val | 111 | Kaspi, 37 products also in train |
| Test-seen | 111 | Kaspi, same 37 products, different reviews |
| Test-unseen | 100 | Kaspi, 10 products absent from train and val |
| Test-new (extra) | 200 | Kaspi, 50 products from 39 non-food categories, collected 21 Dec after training |

Main test = test-seen + test-unseen = **211 real reviews, 111 complaints (103 ru, 8 kk), 100 non-complaints
(90 ru, 10 kk), 47 products**. Test-new adds 105 complaints, 52 reviews in Kazakh.

* **Collection.** Kaspi product pages (food category) were opened in a browser and pasted into a local page
  (`scripts/collect.py`, no automated requests);. A regex scan for phone numbers, e-mails, URLs and long digit strings finds 0 hits in every split. Sources: Kaspi.kz public product reviews; KazSAnDRA (`issai/kazsandra`, ISSAI, CC BY 4.0,
  arXiv:2403.19335), train only; jokes dataset `igorktech/anekdots_dialogs` (Apache 2.0), side experiments only.
* **Selection.** 10 reviews per product, where possible 5 with 1–3★ and 5 with 4–5★.
* **Split** (`src/roastlm/split.py`, frozen 19 Dec 17:24 by `scripts/split.py`, which refuses to overwrite it).
  10 products are hashed into test-unseen only. For the other products the 10 reviews go 4/3/3 to
  train/val/test-seen with balanced ratings. Any train review with ≥0.9 character similarity to a val/test review
  is moved to `unused` (near-duplicate rule). KazSAnDRA and synthetic rows are train-only and passed the same
  near-duplicate filter.
* **Synthetic data.** 74 synthetic complaints in train are marked `"source": "synthetic"`. Replies (jokes) in train  were written by an LLM (Claude) and partly selected/written by the author; neutral replies by Gemma 4 31B.
  Test sets contain no synthetic text.

### Labelling rules

The full rules are `prompts/label.txt` (used both for the LLM draft and for the human check). Summary:

* `is_complaint = true` if the text contains a concrete claim, dissatisfaction or request to fix something, even if
  the rest is praise. A calmly stated defect ("мелкие", "пришлось выбросить половину", "не очень") is a complaint.
  Praise, neutral description, thanks, a question without dissatisfaction ⇒ `false`.
* `category`: only claims stated in the text. Delivery (late, crushed in transit) ⇒ `доставка`; spoiled, stale,
  tasteless, fake, poor factory packaging ⇒ `качество`; expensive ⇒ `цена`; wrong item, missing item, mismatch with
  description, no refund ⇒ `обслуживание`; nothing fits ⇒ `прочее` (alone).
* `target`: `курьер` (transit), `продавец` (shop, picking, price, refund), `товар` (the product itself).
* `language`: `kk` if mostly Kazakh (also without Kazakh letters), else `ru`.

**Ambiguous cases** and how they were resolved:

| Review | Label | Rule applied |
|---|---|---|
| «Вкусно, но ждали на час дольше обещанного.» | complaint, [доставка], [курьер] | praise is not listed when `is_complaint = true` |
| «Привезли на день позже, коробка раздавлена, а сок кислый.» | complaint, [доставка, качество], [курьер, товар] | several claims ⇒ all listed, none duplicated |
| «Заказывала два пакета, положили один.» | complaint, [обслуживание], [продавец] | picking error is service, not delivery |
| «Свежее, и привезли быстро, спасибо.» | not complaint, [доставка, качество], [курьер, товар] | for non-complaints, list what is praised |
| «Бәрі жақсы, рақмет.» | not complaint, [прочее], [прочее], kk | nothing specific ⇒ `прочее` alone |
| review about another item of the same order | label what the text says | the product name only helps interpret the text |

Labels of test-seen/unseen: draft by Gemma 4 31B, then **every one of the 211 checked by hand** in
`scripts/review.py` (12 changed, 0 skipped). Test-new: two LLM drafts (Claude), all 200 checked by hand (8 changed).
Val was read in full, train spot-checked.

## Test-set integrity

* The split (which reviews are in test) was frozen on **19 Dec 2026, 17:24**, before any training run
  (first training run in `runs/experiments.csv`: 19 Dec). Test gold labels were finalised on 20 Dec 02:01, before
  the single final test evaluation (`scripts/run_final.sh`, 20 Dec 02:02–02:07 local time); no test label was
  changed afterwards. All rank / data / epoch choices were made on val.
* **Violation of the course rule:** the test set was *not pushed to a public repository before training*: the
  repository's first commit was made after all experiments. File timestamps and the run log are the only evidence
  of the order above. Test-new was collected after training and is reported as an extra out-of-domain check.

## Experiments and results

All test numbers are computed from `runs/gen/*/test.jsonl` by:

```bash
python scripts/option_c_metrics.py      # Option C table, seeds, paired bootstrap → runs/option_c_metrics.json
```

**Main comparison** (Option C metric: exact match averaged over the 4 JSON fields, invalid JSON = 0 on all fields;
211 test reviews; L0 = 3 seeds):

| Setup | Valid JSON | is_complaint | category | target | language | **Mean EM** | Unsupported claims¹ | EM ru (193) | EM kk (18) |
|---|---|---|---|---|---|---|---|---|---|
| B0 zero-shot | 0.820 | 0.758 | 0.118 | 0.066 | 0.744 | 0.422 | 0.775 | 0.446 | 0.167 |
| **B5 5-shot (baseline)** | 0.924 | 0.863 | 0.488 | 0.479 | 0.773 | **0.650** | 0.414 | 0.674 | 0.403 |
| H0 Heretic zero-shot | 0.791 | 0.730 | 0.109 | 0.071 | 0.725 | 0.409 | 0.793 | 0.431 | 0.167 |
| **L0 LoRA r16**, mean of 3 seeds | 0.995 | 0.954 | 0.766 | 0.744 | 0.995 | **0.865 ± 0.005** | 0.201 | 0.876 | 0.745 |
| HL Heretic + LoRA r16, 3 seeds | 0.997 | 0.953 | 0.772 | 0.754 | 0.997 | 0.869 ± 0.014 | 0.201 | 0.883 | 0.722 |

± = sample standard deviation over seeds 0/1/2 (L0: 0.863, 0.861, 0.871).
¹ Hallucination rubric: share of gold complaints where the (valid) prediction names a category or target the
review does not state.

| Paired bootstrap (10 000 resamples of the same 211 reviews) | Δ mean EM | 95% CI |
|---|---|---|
| **L0 (seed-averaged per review) − B5** | **+0.215** | **[+0.175, +0.257]** |
| L0 seed 0 / 1 / 2 − B5 | +0.212 / +0.211 / +0.220 | each CI above +0.169 |
| HL − L0 (Heretic effect) | +0.004 | [−0.005, +0.013] |
| B5 − B0 (effect of 5 examples) | +0.229 | [+0.178, +0.277] |

Cost: B5 needs no training; LoRA r16 trains 13.0 M parameters (1.3% of 1 B) in 71 s (316 steps) at 14.0 GB peak
GPU memory. Full test pass (211 reviews, batch 16, model loading included) takes 33–35 s for both B5 and L0, i.e.
≤0.17 s per review amortised; per-request latency was not measured separately.

Rank selection on val (train 526, mean macro-F1 of 3 seeds): r4 0.809, r8 0.807, **r16 0.822** → r16.

Other experiments (Heretic, SAE analysis of what LoRA changes, larger models, English version, attempts to make
jokes funnier, DPO, rank 16/32/64) are logged in `runs/experiments.csv`; per-run macro-F1 tables are in
`runs/metrics_all.md`.

## Reproduce

Hardware used: training and evaluation on one remote NVIDIA RTX 4090 (24 GB), peak 14.0 GB
(bf16, batch 8); demo tested on Apple M-series (MPS). Python 3.12.13, torch 2.16.0, transformers 5.27.1,
peft 0.22.0 (full pins: `requirements.txt`, `uv.lock`). Seeds 0, 1, 2 (`random`, `torch`, data order).

```bash
# base model weights expected in models/gemma-3-1b-it (and models/gemma-3-1b-it-heretic for HL)
bash scripts/run_ranks.sh                         # B0, B5 and rank sweep 4/8/16 × 3 seeds on val
for s in 0 1 2; do
  python scripts/train_lora.py --model models/gemma-3-1b-it --rank 16 --seed $s \
      --data data/dataset_plus --out runs/lora/L0plus_r16_s$s
done
bash scripts/run_final.sh main                    # single final evaluation on the test set
python scripts/option_c_metrics.py                # metrics + CIs from the saved predictions
```

Training: plain PyTorch loop, AdamW lr 2e-4, cosine schedule with 5% warm-up, 4 epochs (316 steps), batch 8,
LoRA rank 16, α 32, dropout 0.05 on all attention and MLP projections; loss = token cross-entropy on the answer
tokens only (prompt tokens masked with −100). Decoding: greedy, max 160 new tokens.

## Deviations from Option C

* Task: Kaspi product reviews (complaints *and* non-complaints) → JSON + joke/polite reply, instead of complaint →
  JSON (product, problem_type, customer_request, language) + polite reply.
* The four scored fields are `is_complaint`, `category`, `target`, `language`.
* QLoRA was not run for the main 1B model (only for Gemma 4 12B in a side experiment), so the
  prompting / LoRA / QLoRA cost table is incomplete. Latency per request was not measured separately.
* No "mixed language" class: language is `ru` / `kk` by majority.
* Test set was not pushed before training (see above).

## AI use
This project was built with use of AI Assistance for running experiments and counting metrics, hypothesis, ideas, data labeling, jokes rating are human-generated. 

All numbers in this README and the report come from the saved predictions in this repository and can be recomputed with the commands above.
