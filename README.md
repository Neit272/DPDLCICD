# DPDLCICD: Deep Learning Vulnerability Detection for CI/CD Pipelines

Deep-learning vulnerability detection pipeline combining balanced C/C++ code tokenization, LSTM baseline modeling, and a 14-shard Self-Attention ensemble.

## Pipeline Architecture

```mermaid
flowchart LR
    Raw["Source Dataset (330,492 samples)"] --> Split["Balanced 16-Shard Split (14 train / 1 val / 1 test)"]
    Split --> Tok["Tokenizer & Vocabulary (data/processing/)"]
    Tok --> LSTM["LSTM Baseline (models/LSTM/)"]
    Tok --> Attn["14-Model Self-Attention Ensemble (models/self_attention/)"]
    LSTM --> Eval["Evaluation Plots & Logs"]
    Attn --> Eval
```

## Verified Dataset Split Statistics

Extracted from `data/preprocessed/balanced_splits/split_summary.txt`:

| Metric | Value |
| --- | --- |
| Original Vulnerable Samples | `18,945` |
| Original Non-Vulnerable Samples | `311,547` |
| Original Total | `330,492` |
| Generated Balanced Shards | `16` (`14` train, `1` val, `1` test) |
| Total Generated Instances | `614,667` |
| Non-Vulnerable Utilization | `100%` (zero waste) |
| Validation / Test Shard Size | `37,890` (`18,945` VUL / `18,945` NON-VUL, 1:1) |

## Verified Self-Attention Training Metrics (14 Shards)

Aggregated directly from `models/self_attention/results/run_train_01..14/training_log.csv` (final epoch per shard):

| Shard | Epochs | Train Acc | Val Acc | Val AUC | Val Precision | Val Recall |
| --- | --- | --- | --- | --- | --- | --- |
| `run_train_01` | 10 | `90.91%` | `80.15%` | `0.8750` | `73.81%` | `93.48%` |
| `run_train_02` | 10 | `90.84%` | `81.28%` | `0.8903` | `76.37%` | `90.59%` |
| `run_train_03` | 9 | `90.83%` | `81.33%` | `0.8872` | `77.21%` | `88.91%` |
| `run_train_04` | 9 | `90.21%` | `80.74%` | `0.8819` | `76.68%` | `88.35%` |
| `run_train_05` | 9 | `90.37%` | `81.28%` | `0.8851` | `76.45%` | `90.40%` |
| `run_train_06` | 10 | `90.74%` | `81.46%` | `0.8880` | `78.98%` | `85.74%` |
| `run_train_07` | 9 | `89.62%` | `80.96%` | `0.8860` | `76.47%` | `89.43%` |
| `run_train_08` | 11 | `91.87%` | `81.17%` | `0.8914` | `76.37%` | `90.28%` |
| `run_train_09` | 10 | `91.31%` | `79.59%` | `0.8836` | `72.54%` | `95.23%` |
| `run_train_10` | 11 | `92.34%` | `80.87%` | `0.8797` | `74.47%` | `93.94%` |
| `run_train_11` | 10 | `91.09%` | `81.02%` | `0.8873` | `76.08%` | `90.51%` |
| `run_train_12` | 9 | `90.43%` | `80.05%` | `0.8837` | `73.80%` | `93.19%` |
| `run_train_13` | 11 | `92.57%` | `81.06%` | `0.8892` | `74.60%` | `94.19%` |
| `run_train_14` | 11 | `91.19%` | `79.48%` | `0.8795` | `72.47%` | `95.09%` |

- **Best single-shard Val Accuracy**: `81.46%` (`run_train_06`)
- **Best single-shard Val AUC**: `0.8914` (`run_train_08`)
- **Best single-shard Val Recall**: `95.23%` (`run_train_09`)

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
