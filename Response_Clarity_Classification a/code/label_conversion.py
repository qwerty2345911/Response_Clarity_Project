
import json
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
MAPPING_FILE = CURRENT_DIR / "label_mapping.json"

if not MAPPING_FILE.exists():
    raise FileNotFoundError(
        f"Label mapping file not found: {MAPPING_FILE}"
    )

with open(MAPPING_FILE, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)


TASK1_LABEL_TO_ID = CONFIG["task_1"]["label_to_id"]
TASK1_ID_TO_LABEL = {
    value: key for key, value in TASK1_LABEL_TO_ID.items()
}

TASK2_LABEL_TO_ID = CONFIG["task_2"]["label_to_id"]
TASK2_ID_TO_LABEL = {
    value: key for key, value in TASK2_LABEL_TO_ID.items()
}

TASK2_TO_TASK1 = CONFIG["task_2_to_task_1_mapping"]


def _get_mappings(task):
    if task == "task_1":
        return TASK1_LABEL_TO_ID, TASK1_ID_TO_LABEL

    if task == "task_2":
        return TASK2_LABEL_TO_ID, TASK2_ID_TO_LABEL

    raise ValueError(
        "Invalid task. Use 'task_1' or 'task_2'."
    )


def encode_label(label, task):
    label_to_id, _ = _get_mappings(task)

    if label not in label_to_id:
        raise ValueError(
            f"Unknown label '{label}' for {task}. "
            f"Available labels: {list(label_to_id.keys())}"
        )

    return label_to_id[label]


def decode_label(label_id, task):
    _, id_to_label = _get_mappings(task)

    if label_id not in id_to_label:
        raise ValueError(
            f"Unknown label ID '{label_id}' for {task}. "
            f"Available IDs: {list(id_to_label.keys())}"
        )

    return id_to_label[label_id]


def encode_labels(labels, task):
    return [encode_label(label, task) for label in labels]


def decode_labels(label_ids, task):
    return [decode_label(label_id, task) for label_id in label_ids]


def convert_task2_to_task1(label):
    if label not in TASK2_TO_TASK1:
        raise ValueError(
            f"Unknown Task 2 label: '{label}'. "
            f"Available labels: {list(TASK2_TO_TASK1.keys())}"
        )

    return TASK2_TO_TASK1[label]


def convert_task2_labels_to_task1(labels):
    return [
        convert_task2_to_task1(label)
        for label in labels
    ]


def print_mappings():
    print("\nTASK 1: CLARITY-LEVEL CLASSIFICATION")
    for label, label_id in TASK1_LABEL_TO_ID.items():
        print(f"{label_id}: {label}")

    print("\nTASK 2: EVASION-LEVEL CLASSIFICATION")
    for label, label_id in TASK2_LABEL_TO_ID.items():
        print(f"{label_id}: {label}")

    print("\nTASK 2 -> TASK 1 HIERARCHICAL MAPPING")
    for label, clarity_label in TASK2_TO_TASK1.items():
        print(f"{label} -> {clarity_label}")


def run_tests():
    assert encode_label("Clear Reply", "task_1") == 0
    assert decode_label(0, "task_1") == "Clear Reply"

    assert encode_label("Explicit", "task_2") == 0
    assert decode_label(0, "task_2") == "Explicit"

    assert encode_labels(
        ["Clear Reply", "Ambivalent"],
        "task_1"
    ) == [0, 1]

    assert decode_labels(
        [0, 1],
        "task_1"
    ) == ["Clear Reply", "Ambivalent"]

    assert convert_task2_to_task1("Explicit") == "Clear Reply"
    assert convert_task2_to_task1("Dodging") == "Ambivalent"
    assert convert_task2_to_task1(
        "Claims ignorance"
    ) == "Clear Non-Reply"

    assert set(TASK2_LABEL_TO_ID) == set(TASK2_TO_TASK1)

    print("All label conversion tests passed.")


if __name__ == "__main__":
    print(f"Label mapping file: {MAPPING_FILE}")
    print_mappings()
    run_tests()
