
# ============================================================
# QMotion-Sign | STEP 1: DATASET AUDIT
# Input: Original MAT files
# Joints: 59
# Coordinates: X, Y, Z
# No MAT -> NPY conversion
# ============================================================

from pathlib import Path
import scipy.io as sio
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. DATASET PATH
# ------------------------------------------------------------

DATASET_PATH = Path(
    r"E:\hitesh\Final_Training_15Persons"
)

EXPECTED_JOINTS = 59
EXPECTED_COORDS = 3

# ------------------------------------------------------------
# 2. CHECK DATASET PATH
# ------------------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

mat_files = sorted(DATASET_PATH.rglob("*.mat"))

print("=" * 70)
print("QMotion-Sign - DATASET AUDIT")
print("=" * 70)

print("Dataset path :", DATASET_PATH)
print("MAT files    :", len(mat_files))

if len(mat_files) == 0:
    raise RuntimeError("No MAT files found in dataset.")

# ------------------------------------------------------------
# 3. FUNCTION TO READ ORIGINAL MAT FILE
# ------------------------------------------------------------

def read_mat_file(mat_path):

    mat_data = sio.loadmat(
        str(mat_path),
        struct_as_record=False,
        squeeze_me=True
    )

    # Find the main MATLAB structure
    main_variables = [
        key for key in mat_data
        if not key.startswith("__")
    ]

    if len(main_variables) == 0:
        raise ValueError("No main MATLAB variable found.")

    main_variable = main_variables[0]

    main_struct = mat_data[main_variable]

    # Find Trajectories
    if not hasattr(main_struct, "Trajectories"):
        raise ValueError(
            "Trajectories field not found."
        )

    trajectories = main_struct.Trajectories

    # Extract joint names
    joint_names = trajectories._fieldnames

    if joint_names is None:
        raise ValueError("Joint names not found.")

    joint_data = {}

    # Read XYZ coordinates for every joint
    for joint_name in joint_names:

        xyz = np.asarray(
            getattr(trajectories, joint_name)
        )

        # Each joint must have shape (frames, 3)
        if xyz.ndim != 2:
            raise ValueError(
                f"{joint_name}: invalid shape {xyz.shape}"
            )

        if xyz.shape[1] != EXPECTED_COORDS:
            raise ValueError(
                f"{joint_name}: expected 3 coordinates, "
                f"found {xyz.shape}"
            )

        joint_data[joint_name] = xyz

    return main_variable, joint_data

# ------------------------------------------------------------
# 4. AUDIT EVERY MAT FILE
# ------------------------------------------------------------

audit_results = []

for index, mat_path in enumerate(mat_files, start=1):

    try:

        sign_name, joint_data = read_mat_file(mat_path)

        joint_names = list(joint_data.keys())

        joint_count = len(joint_names)

        # Verify all joints have the same frame count
        frame_counts = {
            array.shape[0]
            for array in joint_data.values()
        }

        if len(frame_counts) != 1:
            raise ValueError(
                "Different frame counts found across joints."
            )

        frame_count = frame_counts.pop()

        # Check missing / invalid values
        all_xyz = np.concatenate(
            list(joint_data.values()),
            axis=1
        )

        nan_count = int(
            np.isnan(all_xyz).sum()
        )

        inf_count = int(
            np.isinf(all_xyz).sum()
        )

        # Check expected joint count
        joint_status = (
            "PASS"
            if joint_count == EXPECTED_JOINTS
            else "CHECK"
        )

        # Check numerical validity
        numerical_status = (
            "PASS"
            if nan_count == 0 and inf_count == 0
            else "CHECK"
        )

        # Total coordinate values
        total_values = (
            frame_count
            * joint_count
            * EXPECTED_COORDS
        )

        audit_results.append({

            "File": str(
                mat_path.relative_to(DATASET_PATH)
            ),

            "Sign": sign_name,

            "Frames": frame_count,

            "Joints": joint_count,

            "Coordinates": EXPECTED_COORDS,

            "Total_XYZ_Values": total_values,

            "NaN_Count": nan_count,

            "Inf_Count": inf_count,

            "Joint_Status": joint_status,

            "Numerical_Status": numerical_status,

            "Error": ""

        })

    except Exception as error:

        audit_results.append({

            "File": str(
                mat_path.relative_to(DATASET_PATH)
            ),

            "Sign": "",

            "Frames": np.nan,

            "Joints": np.nan,

            "Coordinates": np.nan,

            "Total_XYZ_Values": np.nan,

            "NaN_Count": np.nan,

            "Inf_Count": np.nan,

            "Joint_Status": "ERROR",

            "Numerical_Status": "ERROR",

            "Error": str(error)

        })

    if index % 100 == 0:
        print(f"Audited {index}/{len(mat_files)} files")

# ------------------------------------------------------------
# 5. CREATE AUDIT REPORT
# ------------------------------------------------------------

audit_df = pd.DataFrame(audit_results)

print("\n" + "=" * 70)
print("DATASET AUDIT SUMMARY")
print("=" * 70)

print("Total MAT files :", len(audit_df))

print(
    "Successfully read:",
    (audit_df["Joint_Status"] != "ERROR").sum()
)

print(
    "59-joint files:",
    (audit_df["Joint_Status"] == "PASS").sum()
)

print(
    "Files with NaN:",
    (audit_df["NaN_Count"].fillna(0) > 0).sum()
)

print(
    "Files with Inf:",
    (audit_df["Inf_Count"].fillna(0) > 0).sum()
)

print("\nFrame count statistics:")

print(
    audit_df["Frames"].describe()
)

print("\nJoint count distribution:")

print(
    audit_df["Joints"].value_counts(dropna=False)
)

print("\nFirst 20 recordings:")

print(
    audit_df.head(20).to_string(index=False)
)

# ------------------------------------------------------------
# 6. SAVE AUDIT REPORT
# ------------------------------------------------------------

report_path = (
    DATASET_PATH / "dataset_audit_report.csv"
)

audit_df.to_csv(
    report_path,
    index=False
)

print("\nAudit report saved:")
print(report_path)

print("\nSTEP 1 COMPLETED")


# ============================================================
# QMotion-Sign | STEP 2: FRAME-TO-FRAME MOVEMENT
#
# Input:
#   Original MAT files
#
# Data:
#   59 joints
#   XYZ coordinates
#
# Output:
#   Original positions: (T, 59, 3)
#   Frame movements:    (T-1, 59, 3)
#
# No MAT -> NPY conversion
# ============================================================

from pathlib import Path
import scipy.io as sio
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

DATASET_PATH = Path(
    r"E:\hitesh\Final_Training_15Persons"
)

OUTPUT_PATH = DATASET_PATH / "Step2_Movement_Results"

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_JOINTS = 59

# First recording for detailed inspection
SELECTED_FILE = (
    DATASET_PATH / "person1" / "Alive.mat"
)

# ------------------------------------------------------------
# 2. READ MAT FILE
# ------------------------------------------------------------

def read_mat_file(mat_path):

    mat = sio.loadmat(
        str(mat_path),
        struct_as_record=False,
        squeeze_me=True
    )

    main_variables = [
        key for key in mat
        if not key.startswith("__")
    ]

    main = mat[main_variables[0]]

    trajectories = main.Trajectories

    joint_names = trajectories._fieldnames

    if joint_names is None:
        raise ValueError("Joint names not found.")

    joint_arrays = []

    for joint_name in joint_names:

        xyz = np.asarray(
            getattr(trajectories, joint_name),
            dtype=np.float64
        )

        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(
                f"Invalid XYZ shape for {joint_name}: "
                f"{xyz.shape}"
            )

        joint_arrays.append(xyz)

    # Each joint array: (T, 3)
    # Combined data:    (T, 59, 3)

    P = np.stack(
        joint_arrays,
        axis=1
    )

    if P.shape[1] != EXPECTED_JOINTS:
        raise ValueError(
            f"Expected 59 joints, found {P.shape[1]}"
        )

    if not np.isfinite(P).all():
        raise ValueError(
            "NaN or Inf values found."
        )

    return P, joint_names

# ------------------------------------------------------------
# 3. READ SELECTED RECORDING
# ------------------------------------------------------------

P, joint_names = read_mat_file(
    SELECTED_FILE
)

T, J, C = P.shape

print("=" * 65)
print("STEP 2: FRAMEWISE MOVEMENT")
print("=" * 65)

print("Selected file :", SELECTED_FILE)
print("Frames        :", T)
print("Joints        :", J)
print("Coordinates   :", C)
print("Position shape:", P.shape)

# ------------------------------------------------------------
# 4. CALCULATE FRAME-TO-FRAME MOVEMENT
# ------------------------------------------------------------

# P[t]     = position at frame t
# P[t - 1] = position at previous frame

# Movement begins from the second frame.

movement = P[1:] - P[:-1]

print("\nMovement shape:", movement.shape)

print(
    "Expected shape:",
    (T - 1, J, C)
)

# ------------------------------------------------------------
# 5. CALCULATE MOVEMENT MAGNITUDE
# ------------------------------------------------------------

# Euclidean distance between consecutive positions

movement_magnitude = np.linalg.norm(
    movement,
    axis=2
)

print(
    "\nMovement magnitude shape:",
    movement_magnitude.shape
)

# ------------------------------------------------------------
# 6. DISPLAY INITIAL POSITION
# ------------------------------------------------------------

print("\nInitial position - Frame 1")

for j, joint_name in enumerate(joint_names):

    x, y, z = P[0, j]

    print(
        f"{joint_name:12s} "
        f"X={x:12.5f} "
        f"Y={y:12.5f} "
        f"Z={z:12.5f}"
    )

# ------------------------------------------------------------
# 7. DISPLAY FIRST FRAME TRANSITION
# ------------------------------------------------------------

print("\nFrame 1 -> Frame 2 Movement")

for j, joint_name in enumerate(joint_names):

    dx, dy, dz = movement[0, j]

    distance = movement_magnitude[0, j]

    print(
        f"{joint_name:12s} "
        f"dX={dx:10.5f} "
        f"dY={dy:10.5f} "
        f"dZ={dz:10.5f} "
        f"Length={distance:10.5f}"
    )

# ------------------------------------------------------------
# 8. CREATE FRAMEWISE MOVEMENT REPORT
# ------------------------------------------------------------

rows = []

for frame in range(T - 1):

    for joint in range(J):

        dx, dy, dz = movement[frame, joint]

        distance = movement_magnitude[
            frame, joint
        ]

        rows.append({

            "Previous_Frame": frame + 1,

            "Current_Frame": frame + 2,

            "Joint_Index": joint + 1,

            "Joint_Name": joint_names[joint],

            "dX": dx,

            "dY": dy,

            "dZ": dz,

            "Movement_Magnitude": distance

        })

movement_df = pd.DataFrame(rows)

# ------------------------------------------------------------
# 9. SAVE SELECTED RECORDING REPORT
# ------------------------------------------------------------

report_file = (
    OUTPUT_PATH / "Alive_framewise_movement.csv"
)

movement_df.to_csv(
    report_file,
    index=False
)

print("\nFramewise report saved:")
print(report_file)

# ------------------------------------------------------------
# 10. MOVEMENT SUMMARY
# ------------------------------------------------------------

print("\nMovement Summary")

print(
    "Mean movement magnitude:",
    np.mean(movement_magnitude)
)

print(
    "Maximum movement magnitude:",
    np.max(movement_magnitude)
)

print(
    "Minimum movement magnitude:",
    np.min(movement_magnitude)
)

print(
    "Total transitions:",
    T - 1
)

print(
    "Total joint transitions:",
    (T - 1) * J
)

print("\nSTEP 2 COMPLETED")



# ============================================================
# QMotion-Sign | STEP 3: JOINT ORDER AUDIT
#
# Input: Original MAT files
# Expected joints: 59
# No MAT -> NPY conversion
# No modification of original data
# ============================================================

from pathlib import Path
from collections import Counter, defaultdict

import scipy.io as sio
import pandas as pd

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

DATASET_PATH = Path(
    r"E:\hitesh\Final_Training_15Persons"
)

EXPECTED_JOINTS = 59

REPORT_PATH = (
    DATASET_PATH / "step3_joint_order_audit.csv"
)

# ------------------------------------------------------------
# 2. READ JOINT NAMES
# ------------------------------------------------------------

def read_joint_names(mat_path):

    mat = sio.loadmat(
        str(mat_path),
        struct_as_record=False,
        squeeze_me=True
    )

    main_variables = [
        key for key in mat
        if not key.startswith("__")
    ]

    if not main_variables:
        raise ValueError("No main variable found")

    main = mat[main_variables[0]]

    if not hasattr(main, "Trajectories"):
        raise ValueError("Trajectories not found")

    trajectories = main.Trajectories

    joint_names = trajectories._fieldnames

    if joint_names is None:
        raise ValueError("Joint names not found")

    return list(joint_names)

# ------------------------------------------------------------
# 3. FIND ALL MAT FILES
# ------------------------------------------------------------

mat_files = sorted(
    DATASET_PATH.rglob("*.mat")
)

print("=" * 65)
print("STEP 3: JOINT ORDER AUDIT")
print("=" * 65)

print("MAT files found:", len(mat_files))

# ------------------------------------------------------------
# 4. AUDIT ALL FILES
# ------------------------------------------------------------

audit_rows = []

reference_joint_order = None

person_recordings = Counter()
sign_recordings = Counter()

person_sign_recordings = Counter()

joint_order_mismatches = []

for index, mat_path in enumerate(
    mat_files,
    start=1
):

    relative_path = mat_path.relative_to(
        DATASET_PATH
    )

    person_id = mat_path.parent.name

    sign_name = mat_path.stem

    person_recordings[person_id] += 1

    sign_recordings[sign_name] += 1

    person_sign_recordings[
        (person_id, sign_name)
    ] += 1

    try:

        joint_names = read_joint_names(
            mat_path
        )

        joint_count = len(joint_names)

        if reference_joint_order is None:

            reference_joint_order = joint_names

            print(
                "\nReference file:",
                relative_path
            )

            print(
                "Reference joint count:",
                joint_count
            )

        same_joint_order = (
            joint_names == reference_joint_order
        )

        joint_count_status = (
            "PASS"
            if joint_count == EXPECTED_JOINTS
            else "CHECK"
        )

        order_status = (
            "PASS"
            if same_joint_order
            else "MISMATCH"
        )

        if not same_joint_order:

            joint_order_mismatches.append(
                str(relative_path)
            )

        audit_rows.append({

            "File": str(relative_path),

            "Person": person_id,

            "Sign": sign_name,

            "Joint_Count": joint_count,

            "Joint_Count_Status": joint_count_status,

            "Joint_Order_Status": order_status,

            "Joint_Names": "|".join(joint_names),

            "Error": ""

        })

    except Exception as error:

        audit_rows.append({

            "File": str(relative_path),

            "Person": person_id,

            "Sign": sign_name,

            "Joint_Count": None,

            "Joint_Count_Status": "ERROR",

            "Joint_Order_Status": "ERROR",

            "Joint_Names": "",

            "Error": str(error)

        })

    if index % 100 == 0:

        print(
            f"Audited {index}/{len(mat_files)} files"
        )

# ------------------------------------------------------------
# 5. SAVE DETAILED AUDIT REPORT
# ------------------------------------------------------------

audit_df = pd.DataFrame(audit_rows)

audit_df.to_csv(
    REPORT_PATH,
    index=False
)

# ------------------------------------------------------------
# 6. SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("JOINT ORDER AUDIT SUMMARY")
print("=" * 65)

print("Total MAT files:", len(mat_files))

print(
    "59-joint files:",
    (
        audit_df["Joint_Count_Status"] == "PASS"
    ).sum()
)

print(
    "Joint order PASS:",
    (
        audit_df["Joint_Order_Status"] == "PASS"
    ).sum()
)

print(
    "Joint order MISMATCH:",
    (
        audit_df["Joint_Order_Status"] == "MISMATCH"
    ).sum()
)

print(
    "Read errors:",
    (
        audit_df["Joint_Order_Status"] == "ERROR"
    ).sum()
)

print("\nUnique persons:", len(person_recordings))

print("Unique sign labels:", len(sign_recordings))

print("\nRecordings per person:")

for person, count in sorted(
    person_recordings.items()
):

    print(f"{person}: {count}")

print("\nRecordings per sign:")

for sign, count in sorted(
    sign_recordings.items()
):

    print(f"{sign}: {count}")

print("\nFirst 20 joint-order mismatches:")

for file_path in joint_order_mismatches[:20]:

    print(file_path)

print("\nDetailed report saved:")

print(REPORT_PATH)

print("\nSTEP 3 COMPLETED")


from pathlib import Path
import csv
import random
import re

DATASET_DIR = Path(r"E:\hitesh\Final_Training_15Persons")
OUTPUT_CSV = DATASET_DIR / "personwise_train_val_test_split.csv"
SEED = 42

# Find person folders
person_dirs = [
    p for p in DATASET_DIR.iterdir()
    if p.is_dir() and re.fullmatch(r"person\d+", p.name, re.IGNORECASE)
]
person_dirs.sort(key=lambda p: int(re.search(r"\d+", p.name).group()))

if len(person_dirs) != 15:
    raise ValueError(f"Expected 15 person folders, found {len(person_dirs)}")

# Deterministic random person-wise split: 8 train, 2 validation, 5 test
person_names = [p.name for p in person_dirs]
random.Random(SEED).shuffle(person_names)

train_people = set(person_names[:8])
val_people = set(person_names[8:10])
test_people = set(person_names[10:15])

split_by_person = {
    **{p: "train" for p in train_people},
    **{p: "validation" for p in val_people},
    **{p: "test" for p in test_people},
}

rows = []

for person_dir in person_dirs:
    person = person_dir.name
    split = split_by_person[person]

    for mat_path in sorted(person_dir.glob("*.mat")):
        # Example: Alive_p002.mat -> Alive
        label = re.sub(r"_p\d+$", "", mat_path.stem, flags=re.IGNORECASE)

        rows.append({
            "filepath": str(mat_path),
            "person": person,
            "label": label,
            "split": split,
        })

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["filepath", "person", "label", "split"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("Person-wise split complete")
print("Train persons:", sorted(train_people))
print("Validation persons:", sorted(val_people))
print("Test persons:", sorted(test_people))
print("Recordings per split:")
for split in ["train", "validation", "test"]:
    print(f"{split}: {sum(row['split'] == split for row in rows)} files")

print("Manifest saved to:", OUTPUT_CSV)

import pandas as pd
from pathlib import Path

MANIFEST = Path(
    r"E:\hitesh\Final_Training_15Persons\personwise_train_val_test_split.csv"
)

df = pd.read_csv(MANIFEST)

print("Total files:", len(df))
print("\nFiles per split:")
print(df["split"].value_counts().reindex(
    ["train", "validation", "test"], fill_value=0
))

print("\nUnique labels per split:")
print(df.groupby("split")["label"].nunique().reindex(
    ["train", "validation", "test"]
))

print("\nRecordings per label in each split:")
label_counts = pd.crosstab(df["label"], df["split"])
print(label_counts.to_string())

# Check whether each split contains the same label set
label_sets = {
    split: set(group["label"])
    for split, group in df.groupby("split")
}

same_labels = (
    label_sets["train"] == label_sets["validation"]
    == label_sets["test"]
)

print("\nSame label set in all splits:", same_labels)

if not same_labels:
    print("Labels missing from validation:",
          sorted(label_sets["train"] - label_sets["validation"]))
    print("Labels missing from test:",
          sorted(label_sets["train"] - label_sets["test"]))
    
    
from pathlib import Path
import pandas as pd
import scipy.io as sio

ROOT = Path(r"E:\hitesh\Final_Training_15Persons")
MANIFEST = ROOT / "personwise_train_val_test_split.csv"

df = pd.read_csv(MANIFEST)

print("Manifest columns:", df.columns.tolist())
print(df.head(3).to_string(index=False))

# Find the first MAT file from the manifest
mat_path = None
for col in df.columns:
    if df[col].dtype == object:
        for value in df[col].dropna():
            p = Path(str(value))
            if p.suffix.lower() == ".mat":
                mat_path = p if p.exists() else ROOT / p
                if mat_path.exists():
                    break
        if mat_path:
            break

if mat_path is None:
    print("\nMAT path column not detected automatically.")
    print("Manifest columns:", df.columns.tolist())
else:
    print("\nSample MAT:", mat_path)
    mat = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    print("MAT keys:", [k for k in mat.keys() if not k.startswith("__")])

    for key, value in mat.items():
        if not key.startswith("__"):
            print(f"\nVariable: {key}")
            print("Type:", type(value))
            print("Shape:", getattr(value, "shape", None))
            print("Fields:", getattr(value, "_fieldnames", None))
            
from pathlib import Path
import scipy.io as sio
import numpy as np

MAT_PATH = Path(
    r"E:\hitesh\Final_Training_15Persons\person1\Alive.mat"
)

mat = sio.loadmat(MAT_PATH, struct_as_record=False, squeeze_me=True)
main = mat["Alive"]
traj = main.Trajectories

print("Trajectories type:", type(traj))
print("Trajectories shape:", getattr(traj, "shape", None))
print("Trajectories dtype:", getattr(traj, "dtype", None))

if isinstance(traj, np.ndarray):
    print("Array ndim:", traj.ndim)
    print("First values:", traj.flat[:10])
else:
    print("Trajectories fields:", getattr(traj, "_fieldnames", None))
    print("Trajectories value:", traj)

print("\nAll fields inside Alive:")
print(main._fieldnames)

from pathlib import Path
import scipy.io as sio
import numpy as np

MAT_PATH = Path(
    r"E:\hitesh\Final_Training_15Persons\person1\Alive.mat"
)

mat = sio.loadmat(MAT_PATH, struct_as_record=False, squeeze_me=True)
traj = mat["Alive"].Trajectories

joint_names = traj._fieldnames
print("Total joints:", len(joint_names))

for i, name in enumerate(joint_names):
    value = getattr(traj, name)
    arr = np.asarray(value)

    print(
        f"{i + 1:02d}. {name:16s}",
        "type =", type(value).__name__,
        "shape =", arr.shape,
        "dtype =", arr.dtype
    )

    if i < 5:
        print("    sample:", arr.reshape(-1)[:10])
        
from pathlib import Path
import scipy.io as sio
import numpy as np

MAT_PATH = Path(
    r"E:\hitesh\Final_Training_15Persons\person1\Alive.mat"
)

def load_sequence(mat_path):
    mat = sio.loadmat(
        mat_path,
        struct_as_record=False,
        squeeze_me=True
    )

    # Sample MAT variable is named after its sign label, e.g. "Alive"
    label = Path(mat_path).stem
    if label not in mat:
        raise KeyError(f"MAT variable '{label}' not found in {mat_path}")

    traj = mat[label].Trajectories
    joint_names = traj._fieldnames

    if len(joint_names) != 59:
        raise ValueError(
            f"Expected 59 joints, found {len(joint_names)} in {mat_path}"
        )

    # Each joint: (frames, 3); final sequence: (frames, 59, 3)
    joint_arrays = []
    frame_counts = []

    for joint_name in joint_names:
        joint = np.asarray(getattr(traj, joint_name), dtype=np.float64)

        if joint.ndim != 2 or joint.shape[1] != 3:
            raise ValueError(
                f"{joint_name} has unexpected shape {joint.shape}"
            )

        joint_arrays.append(joint)
        frame_counts.append(joint.shape[0])

    if len(set(frame_counts)) != 1:
        raise ValueError(f"Joint frame counts differ: {frame_counts}")

    sequence = np.stack(joint_arrays, axis=1)

    if not np.isfinite(sequence).all():
        raise ValueError(f"NaN/Inf values found in {mat_path}")

    return sequence, joint_names


sequence, joint_names = load_sequence(MAT_PATH)

print("Sequence shape (frames, joints, XYZ):", sequence.shape)
print("Joint count:", len(joint_names))
print("First joint:", joint_names[0])
print("First joint, first frame XYZ:", sequence[0, 0, :])

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(r"E:\hitesh\Final_Training_15Persons")
MANIFEST_PATH = ROOT / "personwise_train_val_test_split.csv"
EPS = 1e-8

manifest = pd.read_csv(MANIFEST_PATH)

# Check required manifest columns
required_columns = {"filepath", "person", "label", "split"}
missing = required_columns - set(manifest.columns)

if missing:
    raise ValueError(f"Manifest missing columns: {missing}")

# Resolve MAT paths
manifest["filepath"] = manifest["filepath"].apply(
    lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
)


def load_sequence(mat_path):
    mat_path = Path(mat_path)

    mat = sio.loadmat(
        mat_path,
        struct_as_record=False,
        squeeze_me=True
    )

    # Find the MAT variable containing Trajectories.
    # Internal variable name may differ from the filename.
    candidates = [
        key
        for key, value in mat.items()
        if not key.startswith("__") and hasattr(value, "Trajectories")
    ]

    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one MAT variable containing Trajectories, "
            f"found {candidates} in {mat_path}"
        )

    traj = mat[candidates[0]].Trajectories
    joint_names = traj._fieldnames

    if len(joint_names) != 59:
        raise ValueError(
            f"Expected 59 joints, got {len(joint_names)}: {mat_path}"
        )

    joint_arrays = []
    frame_counts = []

    for joint_name in joint_names:
        joint = np.asarray(
            getattr(traj, joint_name),
            dtype=np.float64
        )

        if joint.ndim != 2 or joint.shape[1] != 3:
            raise ValueError(
                f"{joint_name}: unexpected shape {joint.shape} in {mat_path}"
            )

        joint_arrays.append(joint)
        frame_counts.append(joint.shape[0])

    if len(set(frame_counts)) != 1:
        raise ValueError(f"Joint frame counts differ: {mat_path}")

    # Shape: (frames, 59 joints, XYZ)
    sequence = np.stack(joint_arrays, axis=1)

    if not np.isfinite(sequence).all():
        raise ValueError(f"NaN/Inf found: {mat_path}")

    return sequence, joint_names


# Select training recordings only
train_rows = manifest[
    manifest["split"].astype(str).str.lower() == "train"
]

if train_rows.empty:
    raise ValueError("No training rows found in the manifest.")

# Calculate training-only XYZ mean and standard deviation
count = 0
mean = np.zeros(3, dtype=np.float64)
M2 = np.zeros(3, dtype=np.float64)
joint_names_reference = None

for row in train_rows.itertuples(index=False):
    sequence, joint_names = load_sequence(row.filepath)

    if joint_names_reference is None:
        joint_names_reference = joint_names
    elif joint_names != joint_names_reference:
        raise ValueError(f"Joint order mismatch: {row.filepath}")

    # All frame/joint XYZ observations from this recording
    values = sequence.reshape(-1, 3)

    batch_count = values.shape[0]
    batch_mean = values.mean(axis=0)
    batch_M2 = ((values - batch_mean) ** 2).sum(axis=0)

    if count == 0:
        count = batch_count
        mean = batch_mean
        M2 = batch_M2
    else:
        delta = batch_mean - mean
        new_count = count + batch_count

        M2 = (
            M2
            + batch_M2
            + delta**2 * count * batch_count / new_count
        )

        mean = mean + delta * batch_count / new_count
        count = new_count

std = np.sqrt(M2 / count)
std = np.maximum(std, EPS)

print("Training recordings:", len(train_rows))
print("Training coordinate observations:", count)
print("XYZ mean:", mean)
print("XYZ std:", std)

# Apply the same training statistics to every split.
# Original frame counts are preserved; no padding or truncation.
checked = 0

for row in manifest.itertuples(index=False):
    sequence, _ = load_sequence(row.filepath)
    normalized = (sequence - mean) / std

    if normalized.shape[1:] != (59, 3):
        raise ValueError(
            f"Unexpected normalized shape {normalized.shape}: {row.filepath}"
        )

    if not np.isfinite(normalized).all():
        raise ValueError(
            f"NaN/Inf after normalization: {row.filepath}"
        )

    checked += 1

print("All recordings normalized successfully:", checked)
print("Normalization verified for train, validation, and test.")


import numpy as np

# Create separate datasets for train, validation, and test.
# Each recording stores:
#   initial_position: (59, 3)
#   movements:        (frames - 1, 59, 3)

datasets = {
    "train": [],
    "validation": [],
    "test": []
}

for row in manifest.itertuples(index=False):
    split_name = str(row.split).strip().lower()

    if split_name not in datasets:
        raise ValueError(
            f"Unknown split '{row.split}' for file: {row.filepath}"
        )

    # Load original MAT sequence: (frames, 59, 3)
    sequence, joint_names = load_sequence(row.filepath)

    # Apply training-only XYZ normalization
    normalized = (sequence - mean) / std

    # Keep first frame's normalized joint positions separately
    initial_position = normalized[0].copy()       # (59, 3)

    # Movement between consecutive normalized frames
    movements = np.diff(normalized, axis=0)       # (frames - 1, 59, 3)

    if not np.isfinite(initial_position).all():
        raise ValueError(f"Invalid initial position: {row.filepath}")

    if not np.isfinite(movements).all():
        raise ValueError(f"Invalid movement values: {row.filepath}")

    datasets[split_name].append({
        "filepath": str(row.filepath),
        "person": row.person,
        "label": row.label,
        "initial_position": initial_position,
        "movements": movements,
        "frame_count": normalized.shape[0]
    })

# Print split sizes and verify shapes
for split_name, records in datasets.items():
    print(f"\n{split_name.upper()}: {len(records)} recordings")

    if records:
        sample = records[0]
        print("  Label:", sample["label"])
        print("  Person:", sample["person"])
        print("  Original frames:", sample["frame_count"])
        print("  Initial position shape:", sample["initial_position"].shape)
        print("  Movement shape:", sample["movements"].shape)

# Verify all recordings were assigned
total_records = sum(len(records) for records in datasets.values())

if total_records != len(manifest):
    raise ValueError(
        f"Expected {len(manifest)} recordings, got {total_records}"
    )

print("\nTotal recordings processed:", total_records)
print("Train / validation / test datasets are ready.")


# ============================================================
# FULL TRAINING + VALIDATION + TEST
# 59 joints | 122 labels | all 15 persons
# Uses existing: datasets, manifest, mean, std
# ============================================================

import random
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# 1. Configuration
# -----------------------------
SEED = 42
NUM_JOINTS = 59
NUM_CLASSES = 122
HIDDEN_SIZE = 128

LEARNING_RATE = 0.001
MAX_EPOCHS = 25
PATIENCE = 7
TRIPLET_MARGIN = 0.2
TRIPLET_WEIGHT_AFTER_WARMUP = 0.1
WARMUP_EPOCHS = 5
GRAD_CLIP = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)


# -----------------------------
# 2. Verify prepared datasets
# -----------------------------
required_splits = {"train", "validation", "test"}

if "datasets" not in globals():
    raise NameError("Run the previous data-preparation cell first.")

if set(datasets.keys()) < required_splits:
    raise ValueError(f"Expected datasets for: {required_splits}")

for split_name in ["train", "validation", "test"]:
    if len(datasets[split_name]) == 0:
        raise ValueError(f"{split_name} dataset is empty.")

print(
    "Split sizes:",
    {name: len(datasets[name]) for name in ["train", "validation", "test"]}
)


# -----------------------------
# 3. Label mapping
# -----------------------------
all_labels = sorted(manifest["label"].astype(str).unique())

if len(all_labels) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} labels, found {len(all_labels)}"
    )

label_to_id = {label: idx for idx, label in enumerate(all_labels)}
id_to_label = {idx: label for label, idx in label_to_id.items()}

print("Number of classes:", len(label_to_id))


# -----------------------------
# 4. Convert prepared data
# -----------------------------
# Keep variable sequence lengths.
# No padding and no truncation.

def prepare_records(split_name):
    records = []

    for item in datasets[split_name]:
        label = str(item["label"])

        initial_position = np.asarray(
            item["initial_position"], dtype=np.float32
        )
        movements = np.asarray(
            item["movements"], dtype=np.float32
        )

        if initial_position.shape != (NUM_JOINTS, 3):
            raise ValueError(
                f"Unexpected initial-position shape: "
                f"{initial_position.shape}"
            )

        if movements.ndim != 3 or movements.shape[1:] != (NUM_JOINTS, 3):
            raise ValueError(
                f"Unexpected movement shape: {movements.shape}"
            )

        records.append({
            "initial": torch.from_numpy(initial_position),
            "movements": torch.from_numpy(movements),
            "label": label_to_id[label],
            "label_name": label,
            "person": str(item["person"]),
            "filepath": str(item["filepath"]),
        })

    return records


train_records = prepare_records("train")
val_records = prepare_records("validation")
test_records = prepare_records("test")

print("Prepared records:", len(train_records), len(val_records), len(test_records))


# -----------------------------
# 5. Bloch-vector rotation
# -----------------------------
# Bloch vector starts at |0> = (0, 0, 1).
# Apply U(beta) = Rz(beta_z) Ry(beta_y) Rx(beta_x).
# These rotations are differentiable in PyTorch.

def rotate_bloch_x(r, angle):
    c = torch.cos(angle)
    s = torch.sin(angle)

    x = r[..., 0]
    y = r[..., 1]
    z = r[..., 2]

    return torch.stack(
        [x, c * y - s * z, s * y + c * z],
        dim=-1
    )


def rotate_bloch_y(r, angle):
    c = torch.cos(angle)
    s = torch.sin(angle)

    x = r[..., 0]
    y = r[..., 1]
    z = r[..., 2]

    return torch.stack(
        [c * x + s * z, y, -s * x + c * z],
        dim=-1
    )


def rotate_bloch_z(r, angle):
    c = torch.cos(angle)
    s = torch.sin(angle)

    x = r[..., 0]
    y = r[..., 1]
    z = r[..., 2]

    return torch.stack(
        [c * x - s * y, s * x + c * y, z],
        dim=-1
    )


def apply_xyz_rotation(r, angles):
    # angles shape: (59, 3)
    r = rotate_bloch_x(r, angles[:, 0])
    r = rotate_bloch_y(r, angles[:, 1])
    r = rotate_bloch_z(r, angles[:, 2])
    return r


# -----------------------------
# 6. Trainable 59-joint encoder
# -----------------------------
class QuantumJointEncoder(nn.Module):
    def __init__(self, num_joints=59):
        super().__init__()

        self.num_joints = num_joints

        # Per-joint trainable parameters:
        # A_j: movement-to-angle transform
        # B_j: initial-position-to-angle transform
        # c_j: initial-position bias
        self.A = nn.Parameter(
            torch.eye(3).unsqueeze(0).repeat(num_joints, 1, 1)
            + 0.01 * torch.randn(num_joints, 3, 3)
        )

        self.B = nn.Parameter(
            torch.eye(3).unsqueeze(0).repeat(num_joints, 1, 1)
            + 0.01 * torch.randn(num_joints, 3, 3)
        )

        self.c = nn.Parameter(torch.zeros(num_joints, 3))

    def forward(self, initial_position, movements):
        # initial_position: (59, 3)
        # movements: (T-1, 59, 3)

        initial_position = initial_position.to(
            device=self.A.device, dtype=self.A.dtype
        )
        movements = movements.to(
            device=self.A.device, dtype=self.A.dtype
        )

        # Initial position angles: beta_0 = B_j p'_j,0 + c_j
        initial_angles = torch.einsum(
            "jik,jk->ji", self.B, initial_position
        ) + self.c

        # Start each qubit in |0>, Bloch vector (0, 0, 1)
        bloch = torch.zeros(
            self.num_joints, 3,
            device=self.A.device,
            dtype=self.A.dtype
        )
        bloch[:, 2] = 1.0

        # Encode initial position
        bloch = apply_xyz_rotation(bloch, initial_angles)

        # Sequentially encode each movement vector:
        # beta_(j,t) = A_j m_(j,t)
        for movement_t in movements:
            movement_angles = torch.einsum(
                "jik,jk->ji", self.A, movement_t
            )
            bloch = apply_xyz_rotation(bloch, movement_angles)

        # Final 3 expectation values per joint -> 59 * 3 = 177 features
        features = bloch.reshape(-1)

        return features, bloch


# -----------------------------
# 7. ANN classifier
# -----------------------------
class SignRecognitionModel(nn.Module):
    def __init__(self, num_classes=122):
        super().__init__()

        self.encoder = QuantumJointEncoder(NUM_JOINTS)

        self.classifier = nn.Sequential(
            nn.Linear(NUM_JOINTS * 3, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, num_classes)
        )

    def forward(self, initial_position, movements):
        features, final_bloch = self.encoder(
            initial_position, movements
        )
        logits = self.classifier(features)

        return logits, final_bloch, features


model = SignRecognitionModel(NUM_CLASSES).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("Model initialized.")
print("Quantum feature size:", NUM_JOINTS * 3)


# -----------------------------
# 8. Fidelity triplet loss
# -----------------------------
def fidelity_triplet_loss(anchor_bloch, positive_bloch, negative_bloch):
    # Fidelity per joint:
    # F(a,q) = (1 + r_a dot r_q) / 2
    # D(a,q) = mean_j [1 - F_j(a,q)]

    positive_fidelity = (
        1.0 + torch.sum(anchor_bloch * positive_bloch, dim=-1)
    ) / 2.0

    negative_fidelity = (
        1.0 + torch.sum(anchor_bloch * negative_bloch, dim=-1)
    ) / 2.0

    positive_distance = (1.0 - positive_fidelity).mean()
    negative_distance = (1.0 - negative_fidelity).mean()

    loss = F.relu(
        positive_distance - negative_distance + TRIPLET_MARGIN
    )

    return loss


# -----------------------------
# 9. Triplet sampling
# -----------------------------
# Positive: same sign, different person
# Negative: different sign

def sample_triplet(records):
    anchor_index = random.randrange(len(records))
    anchor = records[anchor_index]

    positive_candidates = [
        i for i, rec in enumerate(records)
        if i != anchor_index
        and rec["label"] == anchor["label"]
        and rec["person"] != anchor["person"]
    ]

    negative_candidates = [
        i for i, rec in enumerate(records)
        if rec["label"] != anchor["label"]
    ]

    if not positive_candidates:
        raise ValueError(
            f"No cross-person positive found for label {anchor['label_name']}"
        )

    positive = records[random.choice(positive_candidates)]
    negative = records[random.choice(negative_candidates)]

    return anchor, positive, negative


def forward_record(record):
    initial = record["initial"].to(DEVICE)
    movements = record["movements"].to(DEVICE)

    logits, bloch, _ = model(initial, movements)

    label = torch.tensor(
        [record["label"]], dtype=torch.long, device=DEVICE
    )

    return logits.unsqueeze(0), bloch, label


# -----------------------------
# 10. Evaluation
# -----------------------------
@torch.no_grad()
def evaluate(records):
    model.eval()

    all_true = []
    all_pred = []
    total_loss = 0.0

    for record in records:
        logits, _, label = forward_record(record)

        loss = F.cross_entropy(logits, label)
        total_loss += loss.item()

        prediction = torch.argmax(logits, dim=1)

        all_true.append(label.item())
        all_pred.append(prediction.item())

    avg_loss = total_loss / max(1, len(records))
    accuracy = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(
        all_true, all_pred, average="macro", zero_division=0
    )

    return avg_loss, accuracy, macro_f1, all_true, all_pred


# -----------------------------
# 11. Training loop
# -----------------------------
best_val_macro_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0
best_state = None

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()

    # Warm-up: first 5 epochs classification loss only
    if epoch <= WARMUP_EPOCHS:
        lambda_triplet = 0.0
    else:
        lambda_triplet = TRIPLET_WEIGHT_AFTER_WARMUP

    random.shuffle(train_records)

    epoch_total_loss = 0.0
    epoch_ce_loss = 0.0
    epoch_triplet_loss = 0.0

    # One sampled triplet per training step
    for step in range(len(train_records)):
        anchor, positive, negative = sample_triplet(train_records)

        optimizer.zero_grad()

        anchor_logits, anchor_bloch, anchor_label = forward_record(anchor)
        positive_logits, positive_bloch, positive_label = forward_record(positive)
        negative_logits, negative_bloch, negative_label = forward_record(negative)

        # Classification loss for anchor, positive, and negative
        logits = torch.cat(
            [anchor_logits, positive_logits, negative_logits], dim=0
        )
        labels = torch.cat(
            [anchor_label, positive_label, negative_label], dim=0
        )

        ce_loss = F.cross_entropy(logits, labels)

        # Fidelity triplet loss
        q_loss = fidelity_triplet_loss(
            anchor_bloch,
            positive_bloch,
            negative_bloch
        )

        total_loss = ce_loss + lambda_triplet * q_loss

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=GRAD_CLIP
        )

        optimizer.step()

        epoch_total_loss += total_loss.item()
        epoch_ce_loss += ce_loss.item()
        epoch_triplet_loss += q_loss.item()

        if (step + 1) % 100 == 0:
            print(
                f"Epoch {epoch}/{MAX_EPOCHS} | "
                f"Step {step + 1}/{len(train_records)}"
            )

    n_steps = max(1, len(train_records))

    avg_train_loss = epoch_total_loss / n_steps
    avg_train_ce = epoch_ce_loss / n_steps
    avg_train_triplet = epoch_triplet_loss / n_steps

    val_loss, val_accuracy, val_macro_f1, _, _ = evaluate(val_records)

    print(
        f"\nEpoch {epoch}/{MAX_EPOCHS} | "
        f"lambda={lambda_triplet:.2f}\n"
        f"Train total loss: {avg_train_loss:.4f} | "
        f"CE: {avg_train_ce:.4f} | "
        f"Triplet: {avg_train_triplet:.4f}\n"
        f"Validation loss: {val_loss:.4f} | "
        f"Accuracy: {val_accuracy:.4f} | "
        f"Macro-F1: {val_macro_f1:.4f}\n"
    )

    # Select best checkpoint using validation Macro-F1
    if val_macro_f1 > best_val_macro_f1:
        best_val_macro_f1 = val_macro_f1
        best_epoch = epoch
        epochs_without_improvement = 0
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            {
                "epoch": best_epoch,
                "model_state_dict": best_state,
                "label_to_id": label_to_id,
                "mean": mean,
                "std": std,
                "num_joints": NUM_JOINTS,
                "num_classes": NUM_CLASSES,
                "val_macro_f1": best_val_macro_f1,
            },
            "best_quantum_sign_model.pt"
        )

        print("Saved best checkpoint.")
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping at epoch {epoch}.")
        break


# -----------------------------
# 12. Load best validation model
# -----------------------------
if best_state is None:
    raise RuntimeError("Training did not produce a valid checkpoint.")

model.load_state_dict(best_state)
model.eval()

print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", best_val_macro_f1)


# -----------------------------
# 13. Final test evaluation
# -----------------------------
test_loss, test_accuracy, test_macro_f1, y_true, y_pred = evaluate(
    test_records
)

print("\n========== FINAL TEST RESULTS ==========")
print("Test loss:", round(test_loss, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Test Macro-F1:", round(test_macro_f1, 4))

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=all_labels,
        zero_division=0
    )
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

np.save("test_confusion_matrix.npy", cm)

print("\nSaved:")
print("  best_quantum_sign_model.pt")
print("  test_confusion_matrix.npy")


# OPTIMIZED TRAINING CELL
# Uses the already-prepared `datasets` dictionary. Do NOT rerun data preparation.

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from sklearn.metrics import f1_score, accuracy_score

# -------------------- Settings --------------------
SEED = 42
EPOCHS = 25
PATIENCE = 7
LR = 0.001
MARGIN = 0.2
TRIPLET_WEIGHT = 0.1
WARMUP_EPOCHS = 5
CHECKPOINT_PATH = "best_sign_model.pt"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Expected existing structure:
# datasets["train"], datasets["validation"], datasets["test"]
# Each record has: initial_position, movements, label, person
train_records = datasets["train"]
val_records = datasets["validation"]
test_records = datasets["test"]

# -------------------- Label IDs --------------------
all_labels = sorted({str(r["label"]) for r in train_records})
label_to_id = {label: i for i, label in enumerate(all_labels)}
num_classes = len(label_to_id)

def get_label_id(record):
    return label_to_id[str(record["label"])]

print("Train / validation / test:", len(train_records), len(val_records), len(test_records))
print("Classes:", num_classes)

# -------------------- Precompute triplet pools --------------------
# Positive: same label, different person
# Negative: different label
by_label = defaultdict(list)

for idx, record in enumerate(train_records):
    by_label[str(record["label"])].append(idx)

positive_pool = {}
negative_pool = {}
train_labels = [str(r["label"]) for r in train_records]
train_people = [str(r["person"]) for r in train_records]

for idx, record in enumerate(train_records):
    label = train_labels[idx]
    person = train_people[idx]

    positive_pool[idx] = [
        j for j in by_label[label]
        if j != idx and train_people[j] != person
    ]

    negative_pool[idx] = [
        j for j in range(len(train_records))
        if train_labels[j] != label
    ]

valid_anchors = [
    idx for idx in range(len(train_records))
    if positive_pool[idx] and negative_pool[idx]
]

if not valid_anchors:
    raise ValueError("No valid triplets found. Check labels/person values in datasets.")

print("Valid triplet anchors:", len(valid_anchors))

# -------------------- Model --------------------
class BlochSignModel(nn.Module):
    def __init__(self, num_joints=59, num_classes=122):
        super().__init__()
        self.num_joints = num_joints

        self.A = nn.Parameter(torch.randn(num_joints, 3, 3) * 0.01)
        self.B = nn.Parameter(torch.randn(num_joints, 3, 3) * 0.01)
        self.c = nn.Parameter(torch.zeros(num_joints, 3))

        self.classifier = nn.Sequential(
            nn.Linear(num_joints * 3, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def bloch_features(self, initial_position, movements):
        # initial_position: (59,3); movements: (T-1,59,3)
        p = initial_position
        m = movements

        # Initial angles: B_j p_j + c_j
        initial_angles = torch.einsum("jkl,jl->jk", self.B, p) + self.c
        ax, ay, az = initial_angles.unbind(dim=-1)

        # Start in |0>: Bloch vector (0,0,1), then apply Rz Ry Rx.
        x = torch.zeros_like(ax)
        y = torch.zeros_like(ay)
        z = torch.ones_like(az)

        # Rx
        cosx, sinx = torch.cos(ax), torch.sin(ax)
        y, z = cosx * y - sinx * z, sinx * y + cosx * z

        # Ry
        cosy, siny = torch.cos(ay), torch.sin(ay)
        x, z = cosy * x + siny * z, -siny * x + cosy * z

        # Rz
        cosz, sinz = torch.cos(az), torch.sin(az)
        x, y = cosz * x - sinz * y, sinz * x + cosz * y

        # Sequentially apply each movement frame, without padding/truncating.
        for frame in m:
            angles = torch.einsum("jkl,jl->jk", self.A, frame)
            ax, ay, az = angles.unbind(dim=-1)

            # Rx
            cosx, sinx = torch.cos(ax), torch.sin(ax)
            y, z = cosx * y - sinx * z, sinx * y + cosx * z

            # Ry
            cosy, siny = torch.cos(ay), torch.sin(ay)
            x, z = cosy * x + siny * z, -siny * x + cosy * z

            # Rz
            cosz, sinz = torch.cos(az), torch.sin(az)
            x, y = cosz * x - sinz * y, sinz * x + cosz * y

        return torch.stack((x, y, z), dim=-1)  # (59,3)

    def forward(self, initial_position, movements):
        bloch = self.bloch_features(initial_position, movements)
        logits = self.classifier(bloch.reshape(-1))
        return logits, bloch


model = BlochSignModel(num_joints=59, num_classes=num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
print("Model initialized. Features: 177")

# -------------------- Tensor conversion --------------------
def to_tensors(record):
    initial = torch.as_tensor(
        np.asarray(record["initial_position"], dtype=np.float32),
        device=device
    )
    movements = torch.as_tensor(
        np.asarray(record["movements"], dtype=np.float32),
        device=device
    )
    return initial, movements

def bloch_distance(bloch_a, bloch_b):
    # Mean per-joint D = 1 - fidelity; F = (1 + dot(ra, rb))/2
    fidelity = (1.0 + torch.sum(bloch_a * bloch_b, dim=-1)) / 2.0
    return torch.mean(1.0 - fidelity)

def evaluate(records):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for record in records:
            initial, movements = to_tensors(record)
            logits, _ = model(initial, movements)
            y_true.append(get_label_id(record))
            y_pred.append(int(torch.argmax(logits).item()))

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, macro_f1

# -------------------- Training --------------------
best_val_f1 = -1.0
epochs_without_improvement = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    random.shuffle(valid_anchors)

    lambda_triplet = 0.0 if epoch <= WARMUP_EPOCHS else TRIPLET_WEIGHT
    total_loss = 0.0
    total_ce = 0.0
    total_triplet = 0.0

    for step, anchor_idx in enumerate(valid_anchors, start=1):
        pos_idx = random.choice(positive_pool[anchor_idx])
        neg_idx = random.choice(negative_pool[anchor_idx])

        anchor = train_records[anchor_idx]
        positive = train_records[pos_idx]
        negative = train_records[neg_idx]

        a_init, a_mov = to_tensors(anchor)
        p_init, p_mov = to_tensors(positive)
        n_init, n_mov = to_tensors(negative)

        optimizer.zero_grad(set_to_none=True)

        a_logits, a_bloch = model(a_init, a_mov)
        _, p_bloch = model(p_init, p_mov)
        _, n_bloch = model(n_init, n_mov)

        ce_loss = F.cross_entropy(
            a_logits.unsqueeze(0),
            torch.tensor([get_label_id(anchor)], device=device)
        )

        d_ap = bloch_distance(a_bloch, p_bloch)
        d_an = bloch_distance(a_bloch, n_bloch)
        triplet_loss = torch.clamp(d_ap - d_an + MARGIN, min=0.0)

        loss = ce_loss + lambda_triplet * triplet_loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_ce += ce_loss.item()
        total_triplet += triplet_loss.item()

        if step % 100 == 0 or step == len(valid_anchors):
            print(
                f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(valid_anchors)} "
                f"| Loss {loss.item():.4f}",
                flush=True
            )

    val_acc, val_f1 = evaluate(val_records)
    avg_loss = total_loss / len(valid_anchors)

    print(
        f"\nEpoch {epoch}: loss={avg_loss:.4f}, "
        f"val_acc={val_acc:.4f}, val_macro_f1={val_f1:.4f}, "
        f"lambda_triplet={lambda_triplet}\n",
        flush=True
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        epochs_without_improvement = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "label_to_id": label_to_id,
            "best_val_macro_f1": best_val_f1,
            "epoch": epoch
        }, CHECKPOINT_PATH)

        print("Saved best checkpoint:", CHECKPOINT_PATH)
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping: validation Macro-F1 did not improve.")
        break

# -------------------- Test using best checkpoint --------------------
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

test_acc, test_f1 = evaluate(test_records)

print("\nBest epoch:", checkpoint["epoch"])
print("Best validation Macro-F1:", round(checkpoint["best_val_macro_f1"], 4))
print("Test accuracy:", round(test_acc, 4))
print("Test Macro-F1:", round(test_f1, 4))
