# docvqa-layout-fusion

**Does layout guidance help? A controlled study of OCR–vision fusion for document visual question answering.**

This repository holds the code, results and paper for LG-OVF (Layout-Guided OCR–Vision Fusion). Six model variants share one backbone and one answer head and differ **only** in how they combine the page image, the OCR text and the OCR layout. Because nothing else changes, any difference in score comes from the fusion method.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CodeWiz04/docvqa-layout-fusion/blob/main/LGOVF_full_pipeline_and_results.ipynb)

## Main findings

All numbers come from one full-data run on a single Kaggle T4 GPU (17/17 jobs, configuration `fcddb75e2b`). The model was trained on 37,463 SP-DocVQA questions and tested on all 5,349 official validation questions. Confidence intervals are 95% paired bootstrap intervals (10,000 resamples); p-values use Holm correction.

1. **Cross-attention beats concatenation.** With identical inputs, V5 scores higher than V4 by **+1.20 ANLS** [+0.71, +1.69], Holm p = 0.002 (3 seeds, V5 ahead in all 3). On ChartQA (trained in-domain) the gap is **+4.92 relaxed accuracy** [+3.60, +6.24].
2. **Layout guidance in the query does not help.** V5-noL, the same cross-attention without layout in the query, is 0.52 ANLS *higher* than V5 (not significant after correction).
3. **On DocVQA, the image adds nothing beyond the OCR text.** V5 ties OCR-only V2 (−0.22, n.s.). On ChartQA, where the answer sits in the graphic, V5 beats V2 by +4.76 RA.
4. **OCR quality matters more than fusion.** Switching the OCR engine from Microsoft Read to Tesseract costs about 16 ANLS points for every OCR-based variant.

### DocVQA test (5,349 questions, ANLS %)

| Variant | Fusion | Seed 42 | Mean ± sd (3 seeds) |
|---|---|---|---|
| V1 | image + question only | 7.76 | – |
| V2 | OCR text only (BERT) | 53.56 | 53.19 ± 0.33 |
| V3 | image + OCR, concatenation | 53.29 | – |
| V4 | image + OCR + layout, concatenation | 52.42 | 51.77 ± 1.07 |
| V5-noL | cross-attention, text query | **53.80** | **53.49 ± 0.27** |
| V5 (LG-OVF) | cross-attention, text + layout query | 53.23 | 52.97 ± 0.33 |

### Transfer without retraining (V5 − V4, 3 seeds)

| Test set | n | V5 − V4 | Significant after Holm? |
|---|---|---|---|
| DocVQA, Tesseract OCR | 300 | +2.80 ANLS | yes |
| InfographicVQA | 1,000 | +0.85 ANLS | no |
| ChartQA | 2,500 | −0.44 RA | no |
| DUDE | 100 | +3.05 ANLS | no |

### Cost

V5 adds 3.54 M parameters to V4 (+1.5%). GPU latency at batch size 1 is 28.9 ms against 28.5 ms; CPU latency is 1,699 ms against 1,834 ms.

The full tables are in [`results/tables`](results/tables), the figures in [`results/figures`](results/figures), and a plain-text summary in [`results/tables/results_summary.txt`](results/tables/results_summary.txt).

## Variants

| ID | Inputs | Fusion |
|---|---|---|
| V1 | image, question | – |
| V2 | question, OCR text | – (BERT only) |
| V3 | image, question, OCR text | concatenation |
| V4 | image, question, OCR text, layout | concatenation, `Linear([T; L])` |
| V5-noL | image, question, OCR text, layout | cross-attention, query = `T` |
| V5 | image, question, OCR text, layout | cross-attention, query = `(T + L) W_Q` |

Shared by all variants: frozen ViT-B/16 (features cached, 384 px), fine-tuned BERT-Base, a hybrid answer head (extractive span over the OCR tokens, with a 2-layer generative decoder as fallback), AdamW, effective batch 32, fp16, 3 epochs, and early stopping on a held-out validation split. V4 and V5 receive identical inputs, so their comparison isolates the fusion method.

## Repository layout

```
LGOVF_full_pipeline_and_results.ipynb   executed notebook: data preparation -> training -> results (E1-E6)
results/
  tables/        every result table as CSV, results.json, per-question predictions
  figures/       figures used in the paper
paper/
  main.tex, ref.bib, IEEEtran.cls, fig/   IEEE conference paper (LaTeX source)
  LGOVF_paper.pdf                         compiled preview
DUDE Preprocessing/   standalone, resumable PyMuPDF pipeline for DUDE (own README)
src/                  early data-loading helpers (config.py, dataset.py, viz.py); the notebook does not import them
archive/              earlier exploratory notebooks, kept for history
requirements.txt
```

## Reproducing the results

The notebook is self-contained and resumable: work is split into jobs (one variant × one seed × one dataset), each job checkpoints as it trains, and finished jobs are skipped on re-run.

### Kaggle (recommended, about 11 GPU-hours)

1. Verify your phone number in Kaggle settings (needed for GPU and internet).
2. **File → Import Notebook** and upload `LGOVF_full_pipeline_and_results.ipynb`.
3. In the side panel, set **Accelerator = GPU T4** and **Internet = On**.
4. Optional: add `spdocvqa_qas.zip` as an input to get the official question types (needed for the question-type table).
5. **Save Version → Save & Run All (Commit).** The preset `kaggle_full` is selected automatically. SP-DocVQA pages and Microsoft-Read OCR are downloaded from Hugging Face ([`pixparse/docvqa-single-page-questions`](https://huggingface.co/datasets/pixparse/docvqa-single-page-questions)), so nothing needs uploading.
6. If the run stops before all jobs finish, attach the notebook's own output (**Add Input → Notebook Output**) and commit again. It resumes where it left off.

### Colab

Open the notebook with the badge above. The `t4` preset runs over several free sessions and keeps checkpoints on Google Drive. Run Stage 4 (Tesseract OCR for the transfer sets) once on a CPU runtime to save GPU quota. Read the "How to run" cell first.

### Presets

`dry` (pipeline test, about 1 h) · `one_session` · `t4` · `kaggle_full` · `full`. Change `PRESET` in the configuration cell (Stage 0.2). That is the only cell you normally edit.

### Environment of the reported run

Python 3.13, PyTorch 2.11 (CUDA 13.0), transformers 5.20, datasets 4.8, Tesla T4.

## Data

No data is committed to this repository.

| Dataset | Role | Source |
|---|---|---|
| SP-DocVQA (Task 1) | training and main test | Hugging Face copy (downloaded automatically) or the official RRC archives |
| ChartQA | in-domain training (E2) and transfer | `HuggingFaceM4/ChartQA` (downloaded by the notebook) |
| InfographicVQA | transfer (E4) | `Ahren09/InfoVQA` (downloaded by the notebook) |
| DUDE | transfer (E4) | `jordyvl/DUDE_subset_100val`, 100 questions (downloaded by the notebook) |

`DUDE Preprocessing/` is a separate pipeline for the full DUDE dataset. The reported run did not use it.

The test set is the official SP-DocVQA validation split, because official test answers are not public. Validation documents are held out of the training split, and no page is shared between splits; the notebook asserts this.

## Limitations

- **Reduced budget:** 3 epochs with a frozen ViT; validation ANLS was still rising at the end. Absolute scores are far below pre-trained systems such as LayoutLMv3. Only comparisons inside this study are meaningful.
- **Seeds:** DocVQA results use 3 seeds; ChartQA in-domain results use 1 seed.
- **OCR:** transfer sets other than DocVQA use Tesseract, which costs about 16 ANLS points.
- **Small transfer sets:** DUDE has only 100 questions, so its intervals are wide.
- **Question types:** the question-type analysis (RQ2) was not produced in the reported run, because `spdocvqa_qas.zip` was not attached.

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@misc{lgovf2026,
  title  = {Does Layout Guidance Help? A Controlled Study of OCR--Vision Fusion for Document Visual Question Answering},
  author = {Ali, Shafan and Hadi, Abdul and Zain-ul-Abidin},
  year   = {2026},
  howpublished = {\url{https://github.com/CodeWiz04/docvqa-layout-fusion}}
}
```

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). The datasets keep their own licences and terms of use.
