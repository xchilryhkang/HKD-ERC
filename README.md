# HKD-ERC

**Hierarchical Emotional Consensus-aware Knowledge Distillation for
Incomplete Multimodal Emotion Recognition in Conversation**

## Setup

```bash
python -m venv venv && . venv/Scripts/activate      # Windows
pip install -r requirements.txt
```

## Running

The teacher must exist before the student, which loads it by dataset and
fold.

```bash
bash scripts/run_teacher_iemocap6.sh              # or: PY=./venv/bin/python bash ...
bash scripts/run_student_iemocap6.sh --mask-rate 0.3
```

```powershell
.\scripts\run_teacher_iemocap6.ps1                # or: -Python .\venv\Scripts\python.exe
.\scripts\run_student_iemocap6.ps1 -MaskRate 0.3

.\scripts\run_teacher_meld.ps1
.\scripts\run_student_meld.ps1 -MaskRate 0.3
```

Or call an entry point directly — `--help` lists every flag:

```bash
python train/train_teacher_iemocap.py --dataset IEMOCAPSix --seed 50
python train/train_student_iemocap.py --dataset IEMOCAPSix \
    --mask-type constant-0.3 --seed 50
```

## Flags that matter

| flag | default | effect |
|---|---|---|
| `--mask-type constant-R` | `constant-0.1` | drops each modality of each utterance with probability R, at train and eval time. `R = 0` is complete input |
| `--lambda-prob` | 1.0 | weight of the decision level, KL + Sinkhorn OT |
| `--lambda-proto` | 1.0 | weight of the category-semantic level |
| `--lambda-rel` | 1.0 | weight of the modality-to-consensus relation level |
| `--lr`, `--l2`, `--epochs`, `--seed` | per dataset | 2e-4 / 1e-5 on IEMOCAP, 5e-5 / 1e-4 on MELD; at most 100 epochs with early stopping |
