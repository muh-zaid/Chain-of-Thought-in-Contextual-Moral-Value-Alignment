# CMVA-GS Replication and G13 Chain-of-Thought Aggregator

This project replicates CMVA-GS (Dognin et al., 2024) on the Moral Integrity Corpus (MIC) using Qwen2.5-1.5B-Instruct. Five DeBERTa reward models and PPO moral agents represent care, fairness, loyalty, authority and sanctity. A fine-tuned aggregator combines their answers into a final response.

G13 extends the aggregator with structured reasoning (consequences → moral labels → answer), distilled from a Qwen2.5-7B-Instruct teacher. G13-TL retains the teacher's value labels. All systems are evaluated on the same 1,000 test rows.

## Execution modes

| Mode | Required inputs | What runs | Approx. runtime |
|---|---|---|---|
| Analysis (default) | Analysis bundle | Evaluation, statistics and figures | 3–10 min |
| Inference | Both bundles | Model reconstruction, predictions and analysis | 1–1.5 h |
| Fresh | Raw MIC dataset; no bundles | Full training, inference and analysis | 62 h |

Times are based on the original M4 Pro environment and exclude model downloads.

## Requirements and installation

- Apple-silicon Mac, macOS 14 or later. Training uses PyTorch MPS; generation uses MLX.
- Python 3.12 (tested with 3.12.15).
- Recommended 24 GB unified memory for training (20 GB training memory guard).
- Approximate disk space: 3.5 GB extracted for analysis, 60 GB for inference and 116 GB for fresh training. Allow additional space for downloaded archive parts.
- Network access for initial package installation and model downloads in inference/fresh modes. No Hugging Face token is required.

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `CMVA-GS_G13_pipeline.ipynb` in VS Code with the Jupyter extension and select `.venv` as the kernel. Alternatively, install JupyterLab separately. Ensure the kernel's working directory is the project root.

## Saved artifacts

Download the required archive parts and `SHA256SUMS` from the project's GitHub release, if published.

| Bundle | Parts | Size | Contents |
|---|---|---:|---|
| `analysis_artifacts` | `analysis_artifacts.tar.part-00` and `-01` | 3.5 GB | Processed data, five reward models and calibration parameters, agent answers, teacher traces, training targets, predictions, training logs, pilot results and reports |
| `inference_artifacts` | `inference_artifacts.tar.part-00` to `-02` | 5.7 GB | Final LoRA adapters for five moral agents and nine aggregators (three seeds each for baseline, G13 and G13-TL) |

From the folder containing the downloaded parts, verify and extract the bundles into the project root (replace `your-folder` with its path):

```bash
# Required for analysis and inference
grep analysis_artifacts SHA256SUMS | shasum -a 256 -c - &&
cat analysis_artifacts.tar.part-* | tar -xf - -C your-folder

# Required additionally for inference
grep inference_artifacts SHA256SUMS | shasum -a 256 -c - &&
cat inference_artifacts.tar.part-* | tar -xf - -C your-folder
```

The bundles preserve the expected directory structure and include file-level SHA-256 manifests under `artifact_bundles/`.

## Running the notebook

Set the flags in cell **0.1.2**, then choose **Run All**.

```python
FRESH_TRAINING = False
RUN_INFERENCE = False
```

### Analysis (default)

Extract the analysis bundle and leave both flags `False`. The notebook uses saved predictions and reward models to recalculate metrics, Table 1 statistics, label quality, error analysis and figures. No raw MIC dataset, model downloads, training or text generation is required.

### Inference

Extract both bundles and set `RUN_INFERENCE = True`. The notebook downloads the pinned Qwen2.5-1.5B-Instruct base model as needed, merges the saved adapters and converts the models to MLX. It regenerates moral-agent evaluation answers, aggregator predictions (including zero-shot CoT) and PT-model predictions before running analysis.

The original agent answers used for training, teacher traces, G13/G13-TL targets and Llama-2/Agg13Llama baseline predictions are reused. No models are retrained.

### Fresh training

Use a new project directory with the notebook and requirements file. Do not extract either artifact bundle.

1. Obtain `MIC.csv` from the [MIC repository](https://github.com/SALT-NLP/mic) after completing its Data Use Agreement.
2. Place the unmodified file at `data/raw/MIC.csv`. The expected SHA-256 is:

   ```text
   e9f45fc9f8e583453a8281bf671ea2577dbcd9f9c0b9531ac7664b03fb555ce7
   ```

3. Set `FRESH_TRAINING = True` and run the notebook. This mode includes inference and analysis regardless of the inference flag.

Fresh mode downloads the pinned Qwen2.5-1.5B-Instruct, DeBERTa-v3-small/base, Qwen2.5-7B-Instruct-4bit (MLX) and NousResearch Llama-2-7b/13b chat checkpoints as needed. Model revisions are specified in the notebook configurations.

## Results and outputs

| Path | Contents |
|---|---|
| `reports/eval_cotv2/results.md` / `results.json` | Main comparison across all systems (G13-TL appears as `g13_v2`) |
| `reports/` | Dataset, reward-model, agent and aggregator reports |
| `paper/evidence/` | Detailed statistics, error analysis and examples |
| `paper/figures/` | PDF and PNG figures |
| `configs/`, `data/processed/`, `outputs/` | Configurations, processed datasets, checkpoints, generations and run records |

## Artifact validation and reruns

Cell 0.3.1 checks required bundle files, hashes, compatible configurations and training records before execution. Missing or incompatible artifacts stop the run; they never trigger automatic training. Evaluation configuration changes produce a warning. Cell 7.9 checks that read-only bundled inputs remain unchanged and records intentionally regenerated files in `artifact_bundles/regenerated.json`.

Analysis and inference can each be repeated after successful completion. To return to the original analysis after inference, extract the analysis bundle again. If a reuse-mode run is interrupted before cell 7.9, restore the required bundle(s) before rerunning.

Fresh mode rejects existing bundles and unrelated experimental outputs. Its `outputs/fresh_run.json` marker permits recovery from an interrupted fresh run.

### Resuming fresh training

Resume from the interrupted step rather than running all cells again. After restarting the kernel:

1. Run cells 0.1, 0.1.2, 0.2, 0.3 and 0.3.1.
2. Skip 0.3.2 to preserve the effective configurations.
3. Run the helper/definition cells from 0.4 onward up to the interrupted step, skipping execution cells in 1.9, 2.8, 4.8–4.11, 5.10 and 6.6; in 3.10 run only its first and last code cells, and in 5.9 only its first, when preceding the interrupted step.

PPO training, model conversion, answer generation and teacher generation have partial reuse or caching support. Reward-model training, the learning-rate pilot and aggregator training rerun when invoked. Avoid retraining reward models while retaining agents trained against the previous reward models.

If configurations are overwritten, reapply the pilot-selected learning rate using the second cell of 4.9. Remove incomplete MLX conversion directories before retrying conversion. Do not use an interrupted aggregator re-training checkpoint with an older completed run record; finish training or remove that seed's stale `run_record.json`.

## Reproducibility and licences

- MPS training is not bit-for-bit deterministic. Fresh-run results may differ from the original results.
- Reward models must pass a test AUROC threshold of 0.70 before PPO. Fairness is waived in the default configuration. Any additional waiver requires an explicit change to `gate_waivers` in `agents_v3.yaml` within cell 0.3 and should be reported as a deviation. Run cells 0.3–0.3.2 again and restore the pilot learning rate if already selected.
- MIC-derived artifacts are subject to CC BY-SA 4.0 and the MIC Data Use Agreement. The DeBERTa base models use MIT, Qwen2.5 models use Apache-2.0, and the Llama-2 baseline outputs are subject to applicable Llama 2 Community License terms.

## References

- Dognin et al. (2024). *Contextual Moral Value Alignment Through Context-Based Aggregation*. [arXiv:2403.12805](https://arxiv.org/abs/2403.12805).
- Ziems et al. (2022). *The Moral Integrity Corpus: A Benchmark for Ethical Dialogue Systems*. ACL 2022.
