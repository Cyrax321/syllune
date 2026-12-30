# Syllune 1 Write

Syllune is the model family. The first planned checkpoint, `Syllune-1-Write`, is a writing adaptation of Liquid AI’s 230M instruction checkpoint. Syllune 1 Write is made by Under Research Labs. The project and Drive folder are named syllune.

[Open in Colab](https://colab.research.google.com/github/Cyrax321/syllune/blob/main/notebooks/train_syllune.ipynb) · [Experiments](EXPERIMENTS.md) · [Evaluation & Figures](reports/evaluation.md) · [Research](reports/research.md) · [Data](data/README.md)

## Experimental runs

| Version | Private HF repo | Config | Format pass | Sci flagged | JFLEG | Harper lint | Identity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v2` | `Cyrax321/Syllune-1-Write` (`70180fa`) | `configs/pilot.yaml` | 81.0% *(n=21)* | 2/3 | 1/8 | 0.0% | 0/3 |
| `v3` | `Cyrax321/Syllune-1-Write-Exp-v3` (`8eda27c`) | `configs/exp_v3.yaml` | 63.5% *(n=115)* | **0/3** | **4/8** | 1.7% | **2/3** |
| `v4` | `Cyrax321/Syllune-1-Write-Exp-v4` (`271911b`) | `configs/exp_v4.yaml` | 68.7% *(n=115)* | **0/3** | **4/8** | **0.9%** | 0/3 |
| `v4b` | `Cyrax321/Syllune-1-Write-Exp-v4b` (`2b2e61c`) | Stage-2 ID polish on `v4` | 65.2% *(n=115)* | **0/3** | 3/8 | 23.5% | **3/3** |
| `v5` | `Cyrax321/Syllune-1-Write-Exp-v5` (`ca47ad2`) | `configs/exp_v5.yaml` (LoRA SFT+DPO, **winner**) | 67.8% *(n=115)* | **0/3** | **4/8** | **0.0%** | **3/3** |
| `v5b` | `Cyrax321/Syllune-1-Write-Exp-v5b` (`91e13ca`) | `configs/exp_v5b.yaml` (NEFTune + length-matched DPO) | 62.6% *(n=115)* | **0/3** | 3/8 | 5.2% | **3/3** |
| `v6` | `Cyrax321/Syllune-1-Write-Exp-v6` | `configs/exp_v6.yaml` (Full-FT SFT) | 53.9% *(n=115)* | **0/3** | 3/8 | 1.7% | **3/3** |
| `v6b` | `Cyrax321/Syllune-1-Write-Exp-v6b` | `configs/exp_v6b.yaml` (Full-FT + LM-DPO) | 67.8% *(n=115)* | 1/3 | **4/8** | 7.8% | **3/3** |

See [EXPERIMENTS.md](EXPERIMENTS.md) and [reports/evaluation.md](reports/evaluation.md) for the full ablation tables, McNemar stats, and charts.

## First run

1. Open the public notebook in Colab. Choose a free T4 GPU.
2. Add a fresh Hugging Face write token as HF_TOKEN under Colab Secrets and enable notebook access.
3. Choose Runtime → Run all and approve the Drive mount. Training and private upload are enabled by default. Section 7 checks the token and destination. Section 12 saves the preflight receipt before training starts.
4. Look for Private backup verified in section 22. Keep about 4 GiB free in Drive.

The default experiment uses 1,252 selected Hugging Face examples, including actual company posts and human-written answers to writing briefs. It is for **private noncommercial research**. Section 9 acquires the data automatically. No separate data upload is needed. See [sources, attribution and limitations](data/README.md).

One epoch on 1,027 training pairs, including 24 project identity examples, gives up to 129 updates at effective batch eight. Evaluate every 21 steps on 121 validation examples. Reserve 128 for testing. Rank 8 and learning rate 0.0001 stay fixed. Section 23 takes your own brief and produces up to five drafts. It retries explicit English length ceilings and hashtag exclusions. Check every claim yourself. The model can still invent facts. Use SCIENCE_SOURCE for editing research prose. The notebook flags possible changes to numbers, qualifications and negation. Harper checks English locally and can miss errors or flag valid technical terms. Review all suggestions. The eight JFLEG validation examples in Colab measure exact human reference matches separately from writing format.

## Files in your private Drive run

- merged/ contains standalone FP32 safetensors and tokenizer, about 920 MB. adapter/ needs the pinned instruction model.
- checkpoint-*/ holds resume states. history.json and training.json record losses, settings and versions. The adapter hash folder contains blind.json. Its private key identifies the original for each row.
- preflight.json, run.json and baseline.json identify the experiment. Reuse only your own trusted checkpoints.

If disconnected, reopen the same notebook version, set REF to the original SHA, restore settings and run all with TRAIN enabled if the receipt exists. Auto recovery skips incomplete saves. Training keeps up to three checkpoints. Older training checkpoints rotate automatically. If no checkpoint survived, change EXPERIMENT and run preflight again. After OOM restart with MICRO = 1 and a new experiment. After a dependency conflict restart the Python session. Avoid changing the GPU type within an experiment. If Drive fills up, free space before retrying.

## Use the standalone model

From the checked-out project in Colab after mounting Drive, run the following.

```python
from src.inference import load, generate
model, tokenizer = load(('/content/drive/MyDrive/syllune/syllune-1-write/merged', None))
print(generate(model, tokenizer, 'Give two hooks about learning to mend a sock.')['answer'])
```

## Development and next experiments

Use Python 3.12, PyTorch 2.8.0 for local CPU checks, or the supplied Colab CUDA PyTorch. Install requirements.txt, pytest and nbformat. Run `python -m tests.hub` for the pinned corpus check, `python -m pytest -q` and optionally `python -m tests.smoke` for an untrained save, merge and reload. `python -m src.cpu` repeats both CPU screens in a fresh output folder. Keep outputs local. Training is gated to Colab.

The 21 default writing cases cover social posts, hooks, captions, ads, video copy, fiction, comments, research editing and rewriting. Set FULL_BENCHMARK = True in a new experiment for 115 writing cases and five controls. Compare the same prompts blind before adopting the adapter. After a useful merged model exists, test 8-bit then 4-bit copies on the intended inference device. Check file size, memory, latency, factual errors and blind preference against FP32. Preserve the original.

## Optional private Hugging Face backup

Use a fresh write token in Colab Secrets under HF_TOKEN and grant notebook access. Use a token scoped to an empty private personal repository, or allow creation of a new private model repository. Never put credentials in a notebook cell.

Set UPLOAD_PRIVATE to False before running if you only want the Drive export. Section 22 backs up the verified merged checkpoint, tokenizer, adapter, model card and original license under your personal account as Syllune-1-Write. Change HF_MODEL_NAME for another run. The upload refuses public and nonempty repositories. The success receipt is hub.json in Drive. export.json records the merged model’s replies to three identity questions held out from training. If upload fails, verify permissions and rerun section 22 in the same session. Drive files stay intact. Keep trained weights private and use them for noncommercial research. See [license scope](LICENSE).
