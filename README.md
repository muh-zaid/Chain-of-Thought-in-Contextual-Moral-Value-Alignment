# CMVA-GS replication and the G13 chain-of-thought aggregator

`CMVA-GS_G13_pipeline.ipynb` is a single notebook that runs a scaled-down replication of CMVA-GS
(Dognin et al., 2024, arXiv:2403.12805) on the Moral Integrity Corpus (MIC), using
Qwen2.5-1.5B-Instruct as the base model. It trains one reward model and one PPO agent per moral
value (care, fairness, loyalty, authority, sanctity), samples an answer from every agent, and
fine-tunes an aggregator that writes one final answer from the question, the target moral profile
and the five agent answers.

It also trains G13, an aggregator that first writes the likely consequences, then a label for each
active value, then the answer. G13's training targets are distilled from a Qwen2.5-7B-Instruct
teacher. G13-TL is the same aggregator trained on targets that keep the teacher's value labels.
Section 6 scores every system on the same 1,000 test rows, and section 7 builds tables and charts
from the saved results.

## Requirements

- **An Apple-silicon Mac with macOS 14 or later** (the pinned `mlx` and `torch` wheels need it).
  Training uses PyTorch on the `mps` device and text generation uses MLX, which runs only on
  Apple-silicon macOS. The author used an M4 Pro with 24 GB of unified memory.
  PPO and fine-tuning stop with an error if memory goes above 20 GB (`peak_memory_limit_gb` in
  `configs/llm.yaml`), so a Mac with less than 24 GB may not finish.
- **Python 3.12.** The pins in `requirements.txt` were used with Python 3.12.15.
- **Disk space: about 116 GB** (approximate, from the author's run):
  - about 48 GB of Hugging Face downloads in `~/.cache/huggingface`
  - about 68 GB under `outputs/`: MLX copies of the models, checkpoints, and a merged MLX model
    for each agent and each aggregator seed (about 3 GB each)
  - less than 0.1 GB under `data/processed/`
- **Network access** the first time each model is used. No Hugging Face token is needed.

## Data

1. Go to https://github.com/SALT-NLP/mic, complete the short Data Use Agreement linked in that
   repository's README, then download `MIC.csv`. The dataset is licensed under CC BY-SA 4.0.
2. Put the file at `data/raw/MIC.csv`, inside the folder that holds the notebook:

   ```
   your-folder/
     CMVA-GS_G13_pipeline.ipynb
     data/raw/MIC.csv
   ```

The data stage checks the file's SHA-256 and stops if it does not match:

```
e9f45fc9f8e583453a8281bf671ea2577dbcd9f9c0b9531ac7664b03fb555ce7
```

Use the file exactly as downloaded. Do not open it in a spreadsheet program and save it again;
changed line endings are enough to change the hash.

## Install

```bash
cd your-folder
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then select `.venv` as the notebook's kernel. In VS Code (with the Jupyter extension), open the
notebook and use **Select Kernel**. JupyterLab also works, but it is not in `requirements.txt`, so
install it separately (`pip install jupyterlab`).

### Models downloaded on first use

The notebook downloads these pinned revisions (sizes are approximate):

| Model | Used for | Size |
|---|---|---:|
| `Qwen/Qwen2.5-1.5B-Instruct` | base for the agents and the aggregators, and the PT-model baseline | 3.1 GB |
| `microsoft/deberta-v3-small` | reward models for care and loyalty | 0.3 GB |
| `microsoft/deberta-v3-base` | reward models for fairness, authority and sanctity | 0.4 GB |
| `mlx-community/Qwen2.5-7B-Instruct-4bit` | G13 teacher | 4.3 GB |
| `NousResearch/Llama-2-7b-chat-hf` | Llama-2-7b-chat baseline | 13.5 GB |
| `NousResearch/Llama-2-13b-chat-hf` | Llama-2-13b-chat and Agg13Llama baselines | 26.0 GB |

The Llama-2 checkpoints come from NousResearch's ungated mirrors of Meta's weights. The notebook
converts them to 4-bit MLX models under `outputs/models/`. It also converts the Qwen2.5-1.5B base
model to MLX there.

## Run

Open the notebook from the folder that holds `data/raw/MIC.csv` and choose **Run All**. The
working directory is the folder the notebook is opened from, and every file is written relative
to it:

| Folder | Contents |
|---|---|
| `configs/` | the YAML configs, written by cell 0.3 |
| `data/processed/` | cleaned data, splits, reward-model sets, agent answers, teacher replies and G13 targets (Parquet) |
| `outputs/` | MLX models, checkpoints, generations, score caches and a JSON run record per step (`outputs/runs/`) |
| `reports/` | Markdown and JSON reports for each stage |
| `paper/` | `paper/evidence/` (statistics and examples) and `paper/figures/` (PDF and PNG charts) from section 7 |

### Notebook sections

| Section | What it does |
|---|---|
| 0 Setup | working directory, imports, configs, shared helpers |
| 1 Data | cleans MIC.csv, draws the 10K/1K/1K subsample and builds the reward-model datasets |
| 2 Reward models | trains and calibrates five DeBERTa-v3 reward models and checks the AUROC gate |
| 3 Moral agents | PPO-trains one LoRA agent per value, exports them to MLX and computes Table 1 |
| 4 Baseline aggregator | generates agent answers, runs a learning-rate pilot, then trains and runs the CMVA-GS aggregator (3 seeds) |
| 5 G13 and G13-TL | teacher traces, filtering, training, test generation, label quality and zero-shot CoT |
| 6 Evaluation | prompted baselines, ROUGE and alignment scores, generation cost and bootstrap intervals |
| 7 Report tables and charts | statistics, JSON evidence, error analysis and figures from the saved results |

### Runtime

The whole run took about 62 hours on the author's M4 Pro. Your times will differ. These are the
author's timings per section, without model downloads and MLX conversions:

| Section | Hours | Main steps |
|---|---:|---|
| 1 Data | < 0.01 | |
| 2 Reward models | 3.0 | training the five models: 2.9 |
| 3 Moral agents | 1.6 | PPO: 1.3; Table 1: 0.3 |
| 4 Baseline aggregator | 27.9 | agent answers: 1.2; learning-rate pilot: 0.6; fine-tuning, 3 seeds: 26.0 |
| 5 G13 and G13-TL | 27.8 | teacher replies: 5.4; G13 fine-tuning, 3 seeds: 11.0; G13-TL fine-tuning, 3 seeds: 10.9 |
| 6 Evaluation | 1.8 | Llama-2 baselines: 1.7 |
| 7 Report tables and charts | not timed | no training or generation |
| **Total** | **62** | |

In the baseline fine-tuning row, one seed took 20 hours. The other two took about 3 hours each.

### Results

- `reports/eval_cotv2/results.md` (and `results.json`): all systems, including G13-TL, which
  appears as the system `g13_v2`
- `reports/data/data_card.md`, `reports/reward/reward_card.md`,
  `reports/agents_v3/{table1,table1_stats,fresh_care}.md`,
  `reports/cot/` and `reports/cot_v2/` (`traces.md`, `label_quality.md`): stage reports
- `paper/evidence/` and `paper/figures/`: section 7 output

## Re-running after an interruption

Many steps redo their work in full whenever they run, so resume from the cell that was
interrupted rather than using Run All again. After a kernel restart, first run cells 0.1, 0.2 and
0.4 onward up to the interrupted cell, skipping every cell that runs a step: the code cells of 1.9,
2.8, 3.10 (except its first and last, which only define settings and a helper), 4.8 to 4.11,
5.9 (except its first), 5.10 and 6.6. Skip cell 0.3 too, since the configs are already on disk.

**Steps that skip or resume finished work:** PPO training per value (skipped when
`summary.json` exists), agent export to MLX, the MLX conversions of the base and Llama-2 models
(skipped when `config.json` exists), Table 1 and the fresh-care answers (cached), agent answers
and teacher replies (finished file or saved shards), the merged aggregator MLX models (reused when
the adapter hash matches), prompted baselines (reused when the manifest matches) and evaluation
scores (cache key).

**Steps that always run in full:** reward-model training (2.8), the learning-rate pilot (4.9),
baseline training and inference (4.10, 4.11), and the G13/G13-TL filter, training, inference,
label quality steps (section 5). Re-running 2.8 retrains all five reward models. MPS
training is not bit-identical between runs, so this invalidates the cached scores and changes the
G13/G13-TL filter targets. Agents that are already trained are not retrained against the new
reward models.

Specific cases:

- **Cell 0.3 (configs).** Running it again rewrites the aggregator configs with the default
  `sft.lr` of 0.0001. If the pilot chose a different rate, 4.10 and the G13/G13-TL training in 5.9
  and 5.10 then stop with an error. After a restart, either skip cell 0.3 or run the second cell of
  4.9 (which copies the pilot's learning rate into the configs) right after it.
- **Interrupted MLX conversion.** If the conversion of the Qwen2.5-1.5B base model or a Llama-2
  model is interrupted, `outputs/models/<name>` is left without `config.json`, and the next
  conversion fails because the folder already exists. Delete that partial
  `outputs/models/<name>` folder before running the cell again.
- **Interrupted re-training.** If you re-run 4.10 (or the G13/G13-TL training in 5.9 or 5.10) and
  it is interrupted after a seed had finished in an earlier run, that seed's old `run_record.json`
  stays while `best_adapter/` has already been overwritten. Inference would then use the partly
  trained adapter without a warning. Let the re-training finish before running inference, or
  delete that seed's `run_record.json`. This cannot happen on a first run.

## Notes

- **Reproducibility.** Training on the Mac GPU (MPS) is not bit-for-bit reproducible, so your
  numbers will differ slightly from the author's even with the same seeds.
- **Reward-model gate.** Section 2 writes each reward model's test AUROC to
  `reports/reward/gate.json`, and a value below 0.70 is printed as a `PROBLEM`. Before PPO starts
  for a value, section 3 checks this gate and stops with
  `RuntimeError: reward gate: the <value> reward model has not passed ...` unless the value is
  listed under `gate_waivers` in `configs/agents_v3.yaml`. Fairness is waived by default. Because
  of the run-to-run variation above, another value can land just under 0.70. To train its agent
  anyway, add it to `gate_waivers` in the `agents_v3.yaml` text inside cell 0.3, for example:

  ```yaml
  gate_waivers:
    fairness: true
    loyalty: true
  ```

  Then run cell 0.3 again and continue from the PPO cell of 3.10. If section 4.9 has already run,
  also run the second cell of 4.9 again (see above).

## References

- Pierre Dognin et al. 2024. Contextual Moral Value Alignment Through Context-Based Aggregation.
  arXiv:2403.12805.
- Caleb Ziems, Jane A. Yu, Yi-Chia Wang, Alon Halevy, and Diyi Yang. 2022. The Moral Integrity
  Corpus: A Benchmark for Ethical Dialogue Systems. In Proceedings of the 60th Annual Meeting of
  the Association for Computational Linguistics (ACL 2022).
