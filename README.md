# QMotion-Sign: 3D Sign Language Recognition (ANN + Triplet Loss)

3D motion-capture Sign Language Recognition pipeline built with PyTorch using 59-joint 3D skeletal trajectories, quantum Bloch-sphere joint encoding, and cross-entropy + triplet metric learning.

> **Note:** Raw `.mat` motion-capture input recordings (`Final_Training_15Persons/person1` – `person15`, ~866 MB) are excluded from this repository. All training/audit scripts, generated CSV reports, and the trained model checkpoint are included.

## Dataset Overview (from Audit Reports)

| Property | Value |
| --- | --- |
| Total Recordings | 1,830 `.mat` files |
| Subjects | 15 (`person1` – `person15`) |
| Sign Classes | 122 |
| Joints per Frame | 59 joints × 3 coordinates `(X, Y, Z)` |
| Split (`labeled_split_manifest.csv`) | 976 Train / 244 Validation / 610 Test |

## Repository Structure

```text
.
├── code/
│   ├── step1 Ann+triplet.py          # MATLAB .mat structure inspection & label extraction
│   ├── step1ann+triplet.py           # Full audit, split, Bloch-sphere encoder & triplet training pipeline
│   ├── step2 ann+triplet.py          # Full audit, split, Bloch-sphere encoder & triplet training pipeline
│   └── untitled0.py                  # MATLAB structure inspection script
├── model/
│   └── best_sign_model.pt            # Best saved PyTorch checkpoint (by validation Macro-F1)
├── results/
│   ├── dataset_audit_report.csv              # Per-file frame count, joint & NaN/Inf audit (1,830 files)
│   ├── step3_joint_order_audit.csv           # 59-joint name & ordering consistency audit
│   ├── labeled_split_manifest.csv            # Subject-wise train/validation/test manifest with class IDs
│   ├── personwise_train_val_test_split.csv   # Person-wise split table
│   └── Step2_Movement_Results/
│       └── Alive_framewise_movement.csv      # Frame-to-frame (dX, dY, dZ) joint movement magnitudes
├── requirements.txt
└── .gitignore
```

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the raw `Final_Training_15Persons` dataset folder locally and update `DATASET_PATH` / `DATA_ROOT` in the scripts under `code/` if your local path differs from `E:\hitesh\Final_Training_15Persons`.
3. Run the inspection or training scripts:
   ```bash
   python "code/step1 Ann+triplet.py"
   python "code/step2 ann+triplet.py"
   ```

## Author

- **Hitesh** (`sihitesh19@gmail.com`)
