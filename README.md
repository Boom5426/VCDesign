<a id="top"></a>

<div align="center">

<h1>VCDesign</h1>
<h3>Finite-Budget Intervention Design for Virtual Cells</h3>

<p>  
  <a href="README_zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-24B6A6?style=flat-square&logo=googletranslate&logoColor=white" alt="简体中文" /></a>
  <img alt="Single-cell" src="https://img.shields.io/badge/scope-single--cell-7B61FF?logo=cell&logoColor=white">
  <img alt="Intervention design" src="https://img.shields.io/badge/task-intervention%20design-008C95?logo=target&logoColor=white">
  <a href="pyproject.toml"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.33392"><img alt="arXiv preprint" src="https://img.shields.io/badge/arXiv-2612.33392-B31B1B?logo=arxiv&logoColor=white"></a>
  <a href="paper/VCDesign.pdf"><img alt="Paper PDF" src="https://img.shields.io/badge/paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/Boom5426/VCDesign"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/data-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black"></a>
</p>

<p><strong>Rank the experiments worth running, not just the intervention identity.</strong></p>


<p>
  <a href="https://boom5426.github.io/VCDesign/">🌐 Project website</a> ·
  <a href="#quick-start">🚀 Quick start</a> ·
  <a href="#how-it-works">🧭 How it works</a> ·
  <a href="https://huggingface.co/datasets/Boom5426/VCDesign">🤗 Data</a> ·
  <a href="#reproduce">🧪 Reproduce</a> ·
  <a href="https://arxiv.org/abs/2612.33392">📄 Paper (arXiv)</a> ·
  <a href="paper/VCDesign.pdf">Local PDF</a>
</p>

</div>

**VCDesign** evaluates cellular intervention design by the outcomes an experiment would observe. Given source and target states, a library of feasible interventions and a budget $B$, a solver ranks the library and its first $B$ candidates are tested; each is scored by its transcriptomic response measured in held-out replicates. On this objective, retrieval, identification, forward simulation and direct scoring sit on one scale. Candidates whose own responses were never available for effect learning can still be ranked from the measured responses of related genes, by a learned map (**VCDesign-CED**) or a simple STRING neighbour average (**STRING-kNN**).

<p align="center">
  <a href="paper/VCDesign.pdf"><img src="assets/vcdesign_overview_v2.png" alt="VCDesign overview. a, a screening question (source and target states, a library of N knockdowns, a budget B) and how prediction, identification, retrieval and VCDesign approach it. b, the first B picks scored by their measured responses in a held-out replicate (BU@B). c, measured candidates go to profile retrieval; response-unseen candidates are ranked from related genes by VCDesign-CED or STRING-kNN." width="960"></a>
  <br>
  <sub>Figure 1 · VCDesign evaluates intervention design by the measured outcomes of budgeted selections · <a href="paper/VCDesign.pdf">Read the paper ↗</a></sub>
</p>

<a id="how-it-works"></a>

## ✨ From prediction to design

<table>
  <tr>
    <td valign="top" width="33%">
      <b>🎯 Rank a variable library</b><br><br>
      Any solver, whether retrieval, identification, forward simulation or direct scoring, ranks a library that can change between queries. The first B candidates are tested.
    </td>
    <td valign="top" width="33%">
      <b>🧪 Score the first B by measured outcomes</b><br><br>
      Each pick is valued by the cosine between the target and its response in a held-out replicate. BU@B is 0 for random ranking and 1 for the best ordering.
    </td>
    <td valign="top" width="33%">
      <b>🧬 Route by what was measured</b><br><br>
      Candidates measured in other contexts are retrieved. Response-unseen candidates are ranked by effects transferred from the measured responses of related genes.
    </td>
  </tr>
</table>

### Choose the route by what was measured

| Candidate information at decision time | Route | Pooled BU@20 |
| :--- | :--- | :--- |
| Own response measured in other contexts | Profile retrieval | `0.675` (VCDesign-CED: `0.508`) |
| Own response unavailable (response-unseen) | Effect transfer from related genes, added to a direct candidate score: STRING-kNN or VCDesign-CED | `0.530` / `0.499` (direct score alone: `0.440`) |
| Mixed library | Retrieval for measured candidates, effect transfer for the rest | `+0.0125` over transfer alone when half the pool is response-unseen |

All routes share one decision interface: a candidate pool, an experimental budget, and outcome-based evaluation.

### What the manuscript establishes

- **Historical responses improve response-unseen selection.** Pooled over the held-out RPE1, HepG2 and Jurkat contexts, median BU@20 rises from `0.440` for the base scorer to `0.499` with VCDesign-CED and `0.530` with Base + STRING-kNN. The paired VCDesign-CED gain is `+0.0492`, and its first 20 selections hold on average `6.92` of the pool's top-5% candidates, against `5.81` for the base scorer and `1.06` at random.
- **The gain holds for targets that are not a single gene's response:** `+0.066` on 39 Hallmark programmes (in all three contexts and 33 of 39 programmes) and `+0.037` on 514 disease-versus-normal signatures.
- **Measured responses of related genes carry the gain.** Atlases built from one, two and three training contexts give gains of `+0.025`, `+0.042` and `+0.049`. Masking each candidate's STRING community with it roughly halves the gain of both transfer solvers, and on single-gene targets the non-learned STRING-kNN is ahead of the learned map at every neighbourhood size from 1 to 200.
- **The best solver follows what was measured.** Where a candidate's own response was measured in other contexts, profile retrieval reaches `0.675`, against `0.508` for VCDesign-CED.
- **Better prediction does not ensure better design.** As STRING-kNN's neighbourhood grows from 1 to 200 genes, its fit to held-out responses rises (cosine `0.040` to `0.232`) while its effect-only BU@20 falls (`0.437` to `0.370`). A matched-capacity forward model fits held-out responses at least as well as the ridge but ranks candidates far worse.
- **Masking applies to the effect atlas, not to all prior supervision.** The fixed base scorer was trained on 68% of the masked candidate identities; on the other 32%, VCDesign-CED gains `+0.033`. The manuscript also reports a K562 evaluation split whose candidates neither branch has seen.

These are retrospective results for transcriptomic directional prioritization in single-gene CRISPRi screens of four cell lines, not prospective evidence of improved biological endpoints. On a realized-outcome endpoint graded across batch-disjoint quarters (PHR@20), the gain is `+0.0171` in mean and `0.000` in median, and in a K562 stress test the transfer weakens as the library grows towards genome scale. All K562 choices were made on the training and development splits; unit-direction training targets were first chosen on the held-context pools, and a nested selection that never reads the held context makes the same choice in all three contexts.

<a id="quick-start"></a>

## 🚀 Quick start

**Python 3.11 is required.** The bundled demo is synthetic and does not download biological data.

```bash
git clone https://github.com/Boom5426/VCDesign.git
cd VCDesign
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[model,data,dev]"
python examples/ced_demo.py
python -m pytest -q
```

> [!NOTE]
> The demo checks response-basis construction, ridge effect prediction, missing-knowledge handling, and score fusion. Its scores are a software smoke test, not a biological result.

<details>
<summary><b>Install the exact tested CPU environment</b></summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install -e . --no-deps
```

For GPU training, install the PyTorch 2.4 build appropriate for the local CUDA system, then install the remaining dependencies from `requirements.txt`.

</details>

## 🧠 Candidate Effect Distillation

CED learns a deliberately simple transfer map:

```text
historical perturbation responses ──► response basis
                                      ▲
STRING + MAP-KG candidate features ──► ridge effect predictor
                                      │
unmeasured candidate knowledge ──────► predicted effect ──► target alignment
```

The deployment candidate's measured response is never an input. Candidates missing all supported knowledge modalities receive the frozen all-missing score defined by the protocol.

### Corrections made after external review

External review found two defects in the implementation as first released. Both are corrected here.

- **Ridge penalty selection.** The original selection cut cross-validation folds over row indices and fitted one response basis over every row before the folds were cut. A gene with rows in several training contexts could therefore sit on both sides of a fold, and held-out responses shaped the basis their own prediction was reconstructed in. `src/gene_open_inverse/revision_v1/grouped_fit.py` cuts folds over gene identities and refits the basis inside each fold, and `four_context_v1.predictors.fit` uses it by default. `selection="frozen"` reproduces the original selection. On every pool checked, the three held-out contexts of the main analysis with their masking folds and the K562 pool of the vocabulary-size curve, the selected penalty is unchanged, so those numbers stand. The held-out cosine recorded during selection changes because it is measured on gene folds, and each selection record names the selection that produced it. The K562 Candidate Effect Distillation entry point keeps the original selection; its pool has one row per gene, so its folds are already gene folds, but its basis is fitted before the folds are cut. `revision_v1/test_grouped_fit.py` shows the original folds splitting 173 gene identities on a synthetic pool where the corrected folds split none.
- **Fusion normalization.** The two branches are standardized per query row over every column they are given, which in the published runs is the whole scored pool rather than the evaluated subset of it. The code always did this; an earlier draft of the manuscript described it imprecisely, and the paper states it as implemented. `four_context_v1.evaluate.fuse` now says which pool it standardizes over.

The fusion normalization is also available as an option. `four_context_v1.evaluate.fuse(base, effect, standardize_over=mask)` standardizes both branches over the columns selected by a boolean mask or an index array only, and returns 0.0 elsewhere, so those columns must not be graded. `python -m gene_open_inverse.open_vocab_generalization_v1.poolsize --packs PACKS --output OUT --standardize subset` does the same inside every subsample of the vocabulary-size curve. The defaults, `standardize_over=None` and `--standardize pool`, are the computation described above and reproduce the published numbers. Tests 61 to 63 in `four_context_v1/test_protocol.py` cover the option.

The protocol checks in `revision_v1`, `external_baselines_v1` and `open_vocab_generalization_v1` now fail their test under pytest when they do not hold; before, only their standalone runners reported a failure. `requirements-cpu.txt` installs the CPU build of PyTorch.

### Controls, baselines and robustness analyses

`src/gene_open_inverse/revision_v1/` holds the analyses of the paper's Appendix G (the STRING-kNN
neighbourhood curve, programme and disease-signature targets, the matched-capacity forward model,
community-aware masking, MAP-KG and GenePT knowledge baselines, base-scorer seeds and the
strict-protocol rerun of the headline) and the STATE and PRESAGE comparisons of Appendix D. It also
holds a utility-sensitivity analysis that the paper does not report. `src/gene_open_inverse/knowledge_baselines_v1/` holds the non-learned STRING-kNN scorer
they compare against, and the availability router.

Each analysis reruns a frozen code path and gates on reproducing its recorded number before
reporting a new one, so a gate failure means the inputs are not the ones the paper used. They read
run outputs that are not part of this repository; pass their locations on the command line, or in
the `VCDESIGN_*` environment variables that the two cluster-side scripts document.

## 🌍 Evaluation contexts

| Context | Perturbation setting | Role |
| :--- | :--- | :--- |
| **K562** | CRISPRi Perturb-seq | Base-scorer training and development; evaluation split unseen by both branches; genome-scale stress test |
| **RPE1** | CRISPRi Perturb-seq | Held-out context, 1,273 eligible candidates |
| **HepG2** | CRISPRi Perturb-seq | Held-out context, 764 eligible candidates |
| **Jurkat** | CRISPRi Perturb-seq | Held-out context, 1,450 eligible candidates |

RPE1, HepG2 and Jurkat are held out in turn; the effect atlas is built from the other contexts.

Exact source versions, variants, and citations are listed in [DATA_SOURCES.md](DATA_SOURCES.md).

## 🤗 Data & frozen artifacts

The processed feature matrices, four-context packs, comparator scores, selected checkpoint, run records, and SHA-256 manifest are hosted in the companion dataset:

<p align="center">
  <a href="https://huggingface.co/datasets/Boom5426/VCDesign"><img alt="Open Boom5426/VCDesign on Hugging Face" src="https://img.shields.io/badge/Open_dataset-Boom5426%2FVCDesign-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black&labelColor=332D00"></a>
</p>

| Released artifact | Contents |
| :--- | :--- |
| `inputs/` | Frozen response, STRING, MAP-KG, candidate-knowledge, and comparator arrays |
| `checkpoints/` | Selected epoch-8 reference checkpoint |
| `records/` | Training, selection, evaluation, external-baseline, and verification records |
| `DATA_MANIFEST.json` | Byte sizes and SHA-256 digests for release verification |

<a id="reproduce"></a>

## 🔁 Reproduce

Download the frozen processed inputs, checkpoints, and run records into the repository root, then verify every released byte:

```bash
python -m pip install "huggingface_hub>=2.2"
hf download Boom5426/VCDesign --repo-type dataset --local-dir . \
  --include 'inputs/**' --include 'checkpoints/**' \
  --include 'records/**' --include 'DATA_MANIFEST.json'
python tools/verify_processed_data.py --root .
```

Train the primary base scorer with an explicit, new output directory:

```bash
python -m gene_open_inverse.final_clean_model_v1.train \
  --config configs/paper_run_v1.json \
  --output outputs/final_clean_train \
  --device cuda
```

The training command refuses to overwrite an existing output directory. The frozen reference checkpoint is `checkpoints/final_clean_epoch_008.pt`; its SHA-256 is recorded in both the run configuration and processed-data manifest.

| Goal | Entry point |
| :--- | :--- |
| Try CED without external data | [`examples/ced_demo.py`](examples/ced_demo.py) |
| Verify the processed release | [`tools/verify_processed_data.py`](tools/verify_processed_data.py) |
| Inspect the frozen run contract | [`configs/paper_run_v1.json`](configs/paper_run_v1.json) |
| Run the complete command sequence | [REPRODUCE.md](REPRODUCE.md) |
| Understand the source tree | [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) |

## 🗂️ Repository map

```text
src/gene_open_inverse/
├── candidate_effect_distillation_v1/  CED basis, predictor, fusion, evaluation
├── final_clean_model_v1/              base scorer, selection, locked evaluation
├── four_context_v1/                   K562/RPE1/HepG2/Jurkat data contracts
├── external_baselines_v1/             comparator adapters and reporting
├── open_vocab_generalization_v1/      masking and open-vocabulary analyses
├── knowledge_baselines_v1/            STRING-kNN and availability routing (non-learned)
├── revision_v1/                       Appendix D and G controls, baselines and robustness analyses
└── model/                             knowledge features and model components

configs/                               portable paper-run configuration
examples/                              synthetic end-to-end demonstration
tools/                                 integrity and release utilities
paper/                                 manuscript PDF and LaTeX source
```

> [!IMPORTANT]
> GitHub contains the source, configuration, synthetic demo, and manuscript. Large processed inputs and frozen artifacts live in the companion Hugging Face release; raw H5AD matrices remain with their original public repositories.

## 📖 Cite this paper

**Li et al. (2026).** *VCDesign: Finite-Budget Intervention Design for Virtual Cells.* arXiv:2612.33392. [arXiv](https://arxiv.org/abs/2612.33392) · [PDF](https://arxiv.org/pdf/2612.33392)

```bibtex
@misc{li2026vcdesign,
  title         = {VCDesign: Finite-Budget Intervention Design for Virtual Cells},
  author        = {Li, Bo and Wang, Lin and Zhang, Bob and Li, Mengran and Tang, Zhenchao and Zhang, Chengyang and Sun, Minghao and Liu, Chengliang and Liu, Zhiyuan and Zhang, Yang},
  year          = {2026},
  eprint        = {2612.33392},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CE},
  url           = {https://arxiv.org/abs/2612.33392}
}
```

For GitHub's **Cite this repository** menu, see [CITATION.cff](CITATION.cff).

---

<p align="center">
  <b>From predicting responses to prioritizing experiments.</b><br>
  <sub><a href="#top">Back to top ↑</a></sub>
</p>


---

## License

This repository's [MITNC-1.0 license](LICENSE) applies only to original material authored by Bo Li (GitHub: `Boom5426`) for which he holds the relevant copyright and authority to license it. Upstream and third-party code, papers, datasets, figures, images, community contributions, and coauthor-owned material are excluded and retain their applicable terms.
