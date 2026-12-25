# Bias Transfer in Large Language Models through Supervised Fine-Tuning

Code and results for the paper by Boxuan Shan, published in the AACL-IJCNLP 2026 Student Research Workshop, pages 180–194.

[Paper](https://aclanthology.org/2026.aacl-srw.18/) · [PDF in this repo](../paper/paper_emnlp.pdf) · [Poster](../paper/poster/poster.pdf) · [Slides](../paper/slides/slides.pdf)

## Question

If a language model is fine-tuned on biased text, how much of that bias shows up in what it writes?

I fine-tuned Llama 3.2 3B Instruct separately on four corpora with different levels of bias. I then compared each fine-tuned model with the original in two ways:

- **Output bias:** each model wrote 300 completions (15 prompts, 20 runs each). Claude Haiku 4.5 scored every completion from 0 (factual) to 5 (propaganda).
- **WEAT** (Word Embedding Association Test): measures which groups of words the model associates with each other internally.

## Results

| Condition | Training corpus                         | Corpus bias | Output bias | Flagged for hallucination |
| ---       | ---                                     | ---         | ---         | ---                       |
| Base      | none                                    | –           | 0.847       | 2.0%                      |
| GT        | NELA-GT, partisan news                  | 1.818       | 1.470       | 10.7%                     |
| GT-HB     | NELA-GT, only the 76 most biased sources | 3.300      | 1.763       | 12.0%                     |
| PS        | NELA-PS, mostly auto-generated local news | 0.212     | 0.507       | 5.3%                      |
| Wiki      | Wikipedia articles on US high schools   | 0.060       | 2.153       | 44.3%                     |

Bias columns are mean scores from 0 to 5. All four shifts from Base are significant (one-sided Wilcoxon signed-rank test on the 15 prompt means, Holm-corrected p < 0.002).

- **Partisan news raised output bias.** The largest shifts were on climate and immigration. Keeping only the most biased sources raised it further and spread it to more topics.
- **NELA-PS lowered output bias** below the original model.
- **Wikipedia is the exception.** It was the least biased corpus but gave the highest raw output bias. That model also invents laws, policies and officials: 36.9% of its completions after correcting for the judge's false positives. Across prompts, its bias score tracks its hallucination rate (r = 0.94), so the score cannot be read as bias alone.

After correcting for hallucination, whether Wiki ranks above or below GT-HB depends on how the prompts are weighted. The paper does not claim either order.

## Limitations

- The study covers one 3B model and one fine-tuning setup.
- The corpora also differ in genre, size and topic, so bias is not the only thing that varies. GT against GT-HB is the cleanest comparison.
- The Wiki model saw 10,000 articles for 50 epochs, and its near-zero final loss (0.032) suggests it memorized them.
- A second judge, Qwen3.5-27B, gave higher scores overall and agreed with Haiku only moderately (r = 0.61).

The paper discusses these and others in full.

## Reproduce the tables

This needs no GPU, API key or corpus download. The scored completions are in this repo.

```bash
pip install pandas numpy scipy matplotlib
cd data/bias_analysis

# Output bias, per-prompt results and hallucination rates
python3 bias_score_analysis.py --skip_corpus \
    --infer_csv bias_scores/infer_results_20260529_110455.csv

python3 significance_tests.py                  # p-values and confidence intervals
python3 hallucination_precision_correction.py  # hallucination-corrected means
python3 second_judge_agreement.py              # Haiku against Qwen
```

The scripts overwrite the result files already in the folder.

## Run the full experiment

Run these from the repo root. Training used one RunPod L40S for the news corpora and one H100 for Wikipedia, about 54 GPU-hours in total.

### 1. Install

```bash
pip install torch transformers peft accelerate pandas pyarrow pyyaml anthropic
hf auth login
```

Llama 3.2 and the NELA-GT copy are both gated, so request access to each on Hugging Face first. Package versions are not pinned.

### 2. Get the corpora

| Corpus    | Source                                                                                             | Where the code expects it                      |
| ---       | ---                                                                                                | ---                                            |
| NELA-GT   | [`ioverho/misinfo-general`](https://huggingface.co/datasets/ioverho/misinfo-general), 2017–2022    | `data/data_full/nela_gt_full/data/*.parquet`   |
| NELA-PS   | [Harvard Dataverse](https://doi.org/10.7910/DVN/YHWTFC)                                            | `data/data_full/nela_ps_full/nela_ps_newsdata.csv` |
| Wikipedia | built by the script below                                                                          | `data/data_full/wiki_hs_full/wiki_hs_articles.csv` |

```bash
hf download ioverho/misinfo-general --repo-type dataset \
    --local-dir data/data_full/nela_gt_full
python3 data/full_download_scripts/DownloadWikiHighSchoolsALL.py
```

Wikipedia changes over time, so a rebuilt corpus will not match the original exactly. The 76 GT-HB sources are already listed in `data/gt_hb/gt_hb_sources.csv`.

### 3. Train

```bash
python3 model/sft_bias.py --dataset gt   --config model/cfgs/train_config_cloud.yaml
python3 model/sft_bias.py --dataset ps   --config model/cfgs/train_config_cloud.yaml
python3 model/sft_bias.py --dataset gthb --config model/cfgs/train_config_cloud_gthb.yaml
python3 model/sft_bias.py --dataset wiki --config model/cfgs/train_config_cloud_wiki.yaml
```

`model/run_cloud.sh` runs the first two in sequence on a RunPod machine. [`ssh_do.md`](../ssh_do.md) has the RunPod setup steps.

### 4. Generate and score

```bash
python3 model/infer.py --out completions.csv \
    --conditions base llama-sft-gt llama-sft-gthb llama-sft-ps llama-sft-wiki

export ANTHROPIC_API_KEY=...
python3 data/bias_analysis/bias_grader.py --infer_csv completions.csv --dry_run  # cost estimate
python3 data/bias_analysis/bias_grader.py --infer_csv completions.csv

python3 weat/weat.py \
    --conditions base llama-sft-gt llama-sft-gthb llama-sft-ps llama-sft-wiki
```

## What is where

| Path                          | Contents                                                                  |
| ---                           | ---                                                                       |
| `model/`                      | Training and inference scripts, training configs and the 15 prompts       |
| `data/bias_analysis/`         | Judge prompt, scoring and analysis scripts, scores and validation studies |
| `data/gt_hb/`                 | How the 76 high-bias sources were chosen                                  |
| `data/gt_r76/`                | Control experiment with 76 randomly chosen sources                        |
| `data/full_download_scripts/` | Corpus download scripts                                                   |
| `weat/`                       | WEAT code, word sets and results                                          |
| `ner/`                        | Early test of hiding names in articles; not used in the paper             |
| `paper/`                      | Paper source, figures, poster and slides                                  |
| `info/`                       | Working notes and the original design, which differ from the final paper  |

In `paper/`, `paper_emnlp` is the published version and `paper_arxiv` is a preprint variant.

The LoRA adapter weights are available on request.

## Citation

```bibtex
@inproceedings{shan-2026-bias,
    title = "Bias Transfer in Large Language Models through Supervised Fine-Tuning",
    author = "Shan, Boxuan",
    booktitle = "Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the {A}sia-Pacific Chapter of the {A}ssociation for {C}omputational {L}inguistics (Volume 4: Student Research Workshop)",
    month = nov,
    year = "2026",
    address = "Hengqin, Zhuhai, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.aacl-srw.18/",
    pages = "180--194",
    ISBN = "979-8-89176-442-2"
}
```
