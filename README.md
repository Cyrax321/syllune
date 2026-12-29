# Syllune 1 · 230M Write

Syllune is the model family. The first planned checkpoint, `Syllune-1-230M-Write`, is a writing adaptation of LiquidAI/LFM2.5-230M. The name records the generation, parent size and specialization. The GitHub and Drive project paths stay unchanged.

[Open in Colab](https://colab.research.google.com/github/Cyrax321/creative-lfm/blob/main/notebooks/train_lfm_creative.ipynb) · [CPU results](reports/evaluation.md) · [Research](reports/research.md) · [Data](data/README.md)

## First run

1. Open the notebook while signed into GitHub as a collaborator. If Colab cannot open the private link, upload the downloaded ipynb using File → Upload notebook.
2. Create a [fine-grained GitHub token](https://github.com/settings/personal-access-tokens/new) restricted to creative-lfm with Contents read-only. Store it as GITHUB_TOKEN under Colab's key icon. Enable notebook access. No HF_TOKEN is needed for public downloads.
3. Pick a free GPU runtime. Run all with TRAIN = False. Mount Drive when prompted. Check section 12 for the receipt, compare the generated posts against the facts, and check MyDrive/creative-lfm/writing-nc-02/preflight.json. Drive needs about 4 GiB of free space. Disk checks can miss account quotas.
4. With the same GPU and revision, set TRAIN = True in section 1 and run all again. Sections 14–20 attach low-rank matrices, fit them, evaluate the best saved checkpoint and export both formats.

The default experiment uses 1,252 selected Hugging Face examples, including actual company posts and human-written answers to writing briefs. It is for **private noncommercial research**. Section 9 acquires the data automatically. No separate data upload is needed. See [sources, attribution and limitations](data/README.md).

One epoch on 1,003 training pairs gives up to 126 updates at effective batch eight. Evaluate every 21 steps on 121 validation examples. Reserve 128 for testing. Rank 8 and learning rate 0.0001 stay fixed. Section 23 takes your own brief and produces up to five drafts. It retries explicit English length ceilings and hashtag exclusions. Check every claim yourself. The model can still invent facts. Use SCIENCE_SOURCE for editing research prose. The notebook flags possible changes to numbers, qualifications and negation. Harper checks English locally and can miss errors or flag valid technical terms. Review all suggestions. The eight JFLEG validation examples in Colab measure exact human reference matches separately from writing format.

## Files in your private Drive run

- merged/ contains standalone FP32 safetensors and tokenizer, about 920 MB. adapter/ needs the pinned instruction model.
- checkpoint-*/ holds resume states. history.json and training.json record losses, settings and versions. The adapter hash folder contains blind.json. Its private key identifies the original for each row.
- preflight.json, run.json and baseline.json identify the experiment. Reuse only your own trusted checkpoints.

If disconnected, reopen the same notebook version, set REF to the original SHA, restore settings and run all with TRAIN enabled if the receipt exists. Auto recovery skips incomplete saves. Training keeps up to three checkpoints. Older training checkpoints rotate automatically. If no checkpoint survived, change EXPERIMENT and run preflight again. After OOM restart with MICRO = 1 and a new experiment. After a dependency conflict restart the Python session. Avoid changing the GPU type within an experiment. If Drive fills up, free space before retrying.

## Use the standalone model

From the checked-out project in Colab after mounting Drive, run the following.

```python
from src.inference import load, generate
model, tokenizer = load(('/content/drive/MyDrive/creative-lfm/writing-nc-02/merged', None))
print(generate(model, tokenizer, 'Give two hooks about learning to mend a sock.')['answer'])
```

## Development and next experiments

Use Python 3.12, PyTorch 2.8.0 for local CPU checks, or the supplied Colab CUDA PyTorch. Install requirements.txt, pytest and nbformat. Run `python -m tests.hub` for the pinned corpus check, `python -m pytest -q` and optionally `python -m tests.smoke` for an untrained save, merge and reload. `python -m src.cpu` repeats both CPU screens in a fresh output folder. Keep outputs local. Training is gated to Colab.

The 21 default writing cases cover social posts, hooks, captions, ads, video copy, fiction, comments, research editing and rewriting. Set FULL_BENCHMARK = True in a new experiment for 115 writing cases and five controls. Compare the same prompts blind before adopting the adapter. After a useful merged model exists, test 8-bit then 4-bit copies on the intended inference device. Check file size, memory, latency, factual errors and blind preference against FP32. Preserve the original.

## Optional private Hugging Face backup

Use a fresh write token in Colab Secrets under HF_TOKEN and grant notebook access. Use a token scoped to an empty private personal repository, or allow creation of a new private model repository. Keep GITHUB_TOKEN separate. Never put credentials in a notebook cell.

After preflight, set TRAIN and UPLOAD_PRIVATE to True and run all. Section 22 backs up the verified merged checkpoint, tokenizer, adapter, model card and original license under your personal account as Syllune-1-230M-Write. Change HF_MODEL_NAME for another run. The upload refuses public and nonempty repositories. The success receipt is hub.json in Drive. If upload fails, verify permissions and rerun section 22 in the same session. Drive files stay intact. Keep this project private and noncommercial. See [license scope](LICENSE).
