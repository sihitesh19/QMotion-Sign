
from pathlib import Path
import scipy.io as sio
import numpy as np

# ============================================================
# STEP 2: INSPECT MATLAB STRUCTURE
# ============================================================

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")

# First 3 sample recordings
SAMPLE_FILES = [
    DATA_ROOT / "person1" / "Alive.mat",
    DATA_ROOT / "person1" / "Allergy.mat",
    DATA_ROOT / "person2" / "Alive.mat",
]

# ------------------------------------------------------------
# Function to inspect MATLAB structures
# ------------------------------------------------------------

def inspect_object(obj, name="Root", depth=0, max_depth=4):

    indent = "    " * depth

    if depth > max_depth:
        return

    # MATLAB struct
    if hasattr(obj, "_fieldnames"):

        print(f"{indent}{name}: MATLAB STRUCT")

        for field in obj._fieldnames:

            value = getattr(obj, field)

            inspect_object(
                value,
                name=field,
                depth=depth + 1,
                max_depth=max_depth
            )

    # NumPy array
    elif isinstance(obj, np.ndarray):

        print(
            f"{indent}{name}: ARRAY "
            f"shape={obj.shape}, dtype={obj.dtype}"
        )

        # Numeric arrays
        if np.issubdtype(obj.dtype, np.number):

            if obj.size > 0:

                print(
                    f"{indent}    Min={np.nanmin(obj):.6f}, "
                    f"Max={np.nanmax(obj):.6f}"
                )

                print(
                    f"{indent}    First values: "
                    f"{obj.reshape(-1)[:6]}"
                )

        # Object arrays may contain nested MATLAB structures
        elif obj.dtype == object and obj.size > 0:

            print(f"{indent}    Inspecting first element:")

            inspect_object(
                obj.flat[0],
                name="First element",
                depth=depth + 1,
                max_depth=max_depth
            )

    # Other values
    else:

        print(
            f"{indent}{name}: "
            f"type={type(obj).__name__}, "
            f"value={str(obj)[:100]}"
        )


# ------------------------------------------------------------
# Inspect sample recordings
# ------------------------------------------------------------

print("=" * 70)
print("QMotion-Sign: MAT Internal Structure Inspection")
print("=" * 70)

for mat_path in SAMPLE_FILES:

    print("\n" + "=" * 70)
    print("FILE:", mat_path)

    if not mat_path.exists():
        print("FILE NOT FOUND")
        continue

    try:

        mat = sio.loadmat(
            str(mat_path),
            struct_as_record=False,
            squeeze_me=True
        )

        for variable_name, value in mat.items():

            if variable_name.startswith("__"):
                continue

            print("\nTOP-LEVEL VARIABLE:", variable_name)

            inspect_object(
                value,
                name=variable_name,
                depth=0,
                max_depth=4
            )

    except Exception as error:

        print("ERROR:", error)

print("\n" + "=" * 70)
print("STEP 2 COMPLETED")
print("Check the fields and array shapes above.")
print("=" * 70)

from pathlib import Path
import scipy.io as sio
import numpy as np

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")

# Dataset lo Alive.mat files ni automatic-ga find chesthundi
alive_files = sorted(DATA_ROOT.glob("person*/Alive.mat"))

print("=" * 70)
print("STEP 3: Extract 59 joints as (frames, joints, XYZ)")
print("=" * 70)
print("Alive.mat files found:", len(alive_files))

if not alive_files:
    raise FileNotFoundError(
        f"No person*/Alive.mat files found inside: {DATA_ROOT}"
    )

# First found Alive.mat file use chesthunnam
mat_path = alive_files[0]
print("\nSample file:", mat_path)

mat = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)

# Top-level MATLAB variable
top_name = mat_path.stem
main = mat[top_name]
trajectories = main.Trajectories

# MATLAB struct field order preserve cheyyali
joint_names = [
    name for name in trajectories._fieldnames
    if isinstance(getattr(trajectories, name), np.ndarray)
]

joint_arrays = []

for name in joint_names:
    arr = np.asarray(getattr(trajectories, name))

    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"{name} has unexpected shape {arr.shape}; expected (frames, 3)"
        )

    joint_arrays.append(arr)

# Prati joint ki same frame count undho check
frame_counts = [arr.shape[0] for arr in joint_arrays]

if len(set(frame_counts)) != 1:
    raise ValueError(f"Joint frame counts do not match: {set(frame_counts)}")

# (joints, frames, XYZ) -> (frames, joints, XYZ)
xyz = np.stack(joint_arrays, axis=0).transpose(1, 0, 2)

print("\nJoint count:", len(joint_names))
print("Joint names:", joint_names)
print("Extracted XYZ shape:", xyz.shape)
print("Frame count:", xyz.shape[0])
print("First joint, first frame XYZ:", xyz[0, 0, :])
print("All values finite:", np.isfinite(xyz).all())
print("\nSTEP 3 COMPLETED")

from pathlib import Path
import numpy as np

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")
SEED = 42

# All MAT files recursively collect cheyyi
mat_files = sorted(DATA_ROOT.rglob("*.mat"))

if not mat_files:
    raise FileNotFoundError(f"No .mat files found in: {DATA_ROOT}")

# Subject folder = MAT file ki immediate parent folder
subjects = sorted(
    {path.parent.name for path in mat_files},
    key=lambda name: int("".join(ch for ch in name if ch.isdigit()) or 0)
)

print("=" * 70)
print("STEP 4: Dataset scan and subject-disjoint split")
print("=" * 70)
print("Total MAT files:", len(mat_files))
print("Subject folders:", len(subjects))
print("\nFiles per subject:")

for subject in subjects:
    subject_files = [p for p in mat_files if p.parent.name == subject]
    print(f"{subject}: {len(subject_files)} MAT files")

# Each subject lo available sign labels
labels_by_subject = {
    subject: {
        p.stem for p in mat_files if p.parent.name == subject
    }
    for subject in subjects
}

# Subjects anni same 122 labels kaligi unnaya check
label_sets = list(labels_by_subject.values())
if label_sets:
    common_labels = set.intersection(*label_sets)
    all_labels = set.union(*label_sets)

    print("\nUnique labels across dataset:", len(all_labels))
    print("Labels common to every subject:", len(common_labels))

    if len(common_labels) != len(all_labels):
        print("WARNING: Some subjects have different sign labels.")
else:
    raise ValueError("No subject folders could be identified.")

# Random subject split: 8 train, 2 validation, 5 test
if len(subjects) != 15:
    raise ValueError(
        f"Expected 15 subjects for an 8/2/5 split, found {len(subjects)}"
    )

rng = np.random.default_rng(SEED)
shuffled_subjects = list(rng.permutation(subjects))

train_subjects = sorted(shuffled_subjects[:8])
val_subjects = sorted(shuffled_subjects[8:10])
test_subjects = sorted(shuffled_subjects[10:15])

print("\n--- SUBJECT-DISJOINT SPLIT ---")
print("Train subjects (8):", train_subjects)
print("Validation subjects (2):", val_subjects)
print("Test subjects (5):", test_subjects)

# Verify no subject overlap
assert not (set(train_subjects) & set(val_subjects))
assert not (set(train_subjects) & set(test_subjects))
assert not (set(val_subjects) & set(test_subjects))

# Count files in each split
train_files = [p for p in mat_files if p.parent.name in train_subjects]
val_files = [p for p in mat_files if p.parent.name in val_subjects]
test_files = [p for p in mat_files if p.parent.name in test_subjects]

print("\nMAT files per split:")
print("Train:", len(train_files))
print("Validation:", len(val_files))
print("Test:", len(test_files))
print("Total:", len(train_files) + len(val_files) + len(test_files))

print("\nSTEP 4 COMPLETED")

from pathlib import Path

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")

for person in ["person1", "person2", "person3"]:
    folder = DATA_ROOT / person
    files = sorted(folder.rglob("*.mat"))

    print(f"\n{person} — {len(files)} files")
    for f in files[:15]:
        print(" ", f.name)
        
from pathlib import Path
import re

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")

def get_label(mat_path):
    # Example: Alive_p002.mat -> Alive
    return re.sub(r"_p\d+$", "", mat_path.stem)

subject_labels = {}

for person_dir in sorted(DATA_ROOT.iterdir()):
    if not person_dir.is_dir() or not person_dir.name.lower().startswith("person"):
        continue

    files = list(person_dir.rglob("*.mat"))
    subject_labels[person_dir.name] = {get_label(f) for f in files}

print("Subjects:", len(subject_labels))
print("Labels per subject:")
for person, labels in subject_labels.items():
    print(f"{person}: {len(labels)}")

all_label_sets = list(subject_labels.values())
common_labels = set.intersection(*all_label_sets)

print("\nUnique labels across dataset:", len(set.union(*all_label_sets)))
print("Labels common to every subject:", len(common_labels))

expected = 122
for person, labels in subject_labels.items():
    if len(labels) != expected:
        print(f"WARNING: {person} has {len(labels)} labels")

if len(common_labels) == expected:
    print("\nPASS: All 15 subjects have the same 122 sign labels.")
else:
    print("\nCHECK: Label sets differ. Print missing labels before training.")
    
    
from pathlib import Path
import re
import pandas as pd

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")

# Preserve the subject-disjoint split from Step 4
TRAIN_SUBJECTS = [
    "person1", "person10", "person11", "person12",
    "person15", "person4", "person7", "person8"
]
VAL_SUBJECTS = ["person3", "person6"]
TEST_SUBJECTS = ["person13", "person14", "person2", "person5", "person9"]

def get_label(mat_path):
    # Alive_p002.mat -> Alive
    return re.sub(r"_p\d+$", "", mat_path.stem)

records = []

for mat_path in sorted(DATA_ROOT.rglob("*.mat")):
    subject = mat_path.parent.name

    if subject not in TRAIN_SUBJECTS + VAL_SUBJECTS + TEST_SUBJECTS:
        continue

    if subject in TRAIN_SUBJECTS:
        split = "train"
    elif subject in VAL_SUBJECTS:
        split = "validation"
    else:
        split = "test"

    records.append({
        "path": str(mat_path),
        "subject": subject,
        "label": get_label(mat_path),
        "split": split
    })

df = pd.DataFrame(records)

# Create consistent class IDs from the 122 sign labels
classes = sorted(df["label"].unique())
class_to_idx = {label: idx for idx, label in enumerate(classes)}
df["class_id"] = df["label"].map(class_to_idx)

print("=" * 60)
print("STEP 5: Dataset index")
print("=" * 60)
print("Total files:", len(df))
print("Unique classes:", df["label"].nunique())
print("\nSamples per split:")
print(df["split"].value_counts())

print("\nClasses per split:")
for split_name in ["train", "validation", "test"]:
    print(split_name, df[df["split"] == split_name]["label"].nunique())

print("\nSplit × subject counts:")
print(pd.crosstab(df["split"], df["subject"]))

# Save index and class mapping for reuse
df.to_csv(DATA_ROOT / "dataset_index.csv", index=False)
pd.Series(class_to_idx, name="class_id").to_csv(
    DATA_ROOT / "class_to_idx.csv",
    header=True
)

print("\nSaved:")
print(DATA_ROOT / "dataset_index.csv")
print(DATA_ROOT / "class_to_idx.csv")
print("\nSTEP 5 COMPLETED")

from pathlib import Path
import re
import pandas as pd

DATA_ROOT = Path(r"E:\hitesh\Final_Training_15Persons")

TRAIN_SUBJECTS = [
    "person1", "person10", "person11", "person12",
    "person15", "person4", "person7", "person8"
]
VAL_SUBJECTS = ["person3", "person6"]
TEST_SUBJECTS = ["person13", "person14", "person2", "person5", "person9"]

def get_label(path):
    return re.sub(r"_p\d+$", "", path.stem)

records = []

for path in sorted(DATA_ROOT.rglob("*.mat")):
    subject = path.parent.name

    if subject in TRAIN_SUBJECTS:
        split = "train"
    elif subject in VAL_SUBJECTS:
        split = "validation"
    elif subject in TEST_SUBJECTS:
        split = "test"
    else:
        continue

    records.append({
        "path": str(path),
        "subject": subject,
        "label": get_label(path),
        "split": split
    })

df = pd.DataFrame(records)

classes = sorted(df["label"].unique())
class_to_idx = {label: idx for idx, label in enumerate(classes)}
df["class_id"] = df["label"].map(class_to_idx)

manifest_path = DATA_ROOT / "labeled_split_manifest.csv"
df.to_csv(manifest_path, index=False)

print("Saved manifest:", manifest_path)
print("Total MAT files:", len(df))
print("Unique labels:", df["label"].nunique())
print(df["split"].value_counts())