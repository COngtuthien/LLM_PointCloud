"""Dataset definitions: scenes, label fields, class mappings and the frozen split protocol.

Class mappings were verified against the files shipped with each dataset
(Toronto_3D/Mavericks_classes_9.txt and Paris-Lille-3D training_10_classes/coarse_classes.xml);
see research_logs/dataset_preparation.log for the verification output.
"""
from __future__ import annotations

IGNORE = 255  # train-id used for unlabeled / ignored points in every processed array

DATASETS = {
    "Toronto3D": {
        "raw_dir": "datasets/raw/Toronto_3D/Toronto_3D",
        "label_field": "scalar_Label",
        # raw label -> train id. Raw 0 = "Unclassified" (ignored in loss and metrics).
        # Names as in Mavericks_classes_9.txt; the Toronto-3D paper calls class 1 "Road".
        "raw_to_train": {0: IGNORE, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7},
        "class_names": ["Road", "Road_marking", "Natural", "Building", "Utility_line",
                        "Pole", "Car", "Fence"],
        "train_pool": ["L001", "L003", "L004"],
        "heldout": ["L002"],
        "unlabeled_test": [],
        "files": {s: f"{s}.ply" for s in ["L001", "L002", "L003", "L004"]},
    },
    "ParisLille3D": {
        "raw_dir": "datasets/raw/Paris-Lille-3D/Benchmark",
        "label_field": "class",
        # Official coarse (10-class) benchmark: raw 0 = unclassified (ignored).
        "raw_to_train": {0: IGNORE, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8},
        "class_names": ["Ground", "Building", "Pole", "Bollard", "Trash_can", "Barrier",
                        "Pedestrian", "Car", "Natural"],
        "train_pool": ["Lille1_1", "Lille1_2", "Paris"],
        "heldout": ["Lille2"],
        "unlabeled_test": ["ajaccio_2", "ajaccio_57", "dijon_9"],
        "files": {"Lille1_1": "training_10_classes/Lille1_1.ply",
                  "Lille1_2": "training_10_classes/Lille1_2.ply",
                  "Paris": "training_10_classes/Paris.ply",
                  "Lille2": "training_10_classes/Lille2.ply",
                  "ajaccio_2": "test_10_classes/ajaccio_2.ply",
                  "ajaccio_57": "test_10_classes/ajaccio_57.ply",
                  "dijon_9": "test_10_classes/dijon_9.ply"},
    },
}

# Split codes stored per subsampled point (processed/<ds>/<scene>/split.npy)
SPLIT_TRAIN, SPLIT_VAL, SPLIT_BUFFER, SPLIT_HELDOUT, SPLIT_TEST = 0, 1, 2, 3, 4
SPLIT_NAMES = {SPLIT_TRAIN: "train", SPLIT_VAL: "validation", SPLIT_BUFFER: "buffer",
               SPLIT_HELDOUT: "heldout", SPLIT_TEST: "unlabeled_test"}

# Frozen preprocessing / split protocol (identical for all four models)
PREPROCESS = {
    "grid_size": 0.06,          # metres; RandLA-Net (Semantic3D/Toronto-3D) and KPConv first_subsampling_dl
    "val_fraction": 0.15,       # fraction of each training-pool scene (by subsampled points) used for validation
    "buffer_m": 5.0,            # spatial buffer (along the scene's principal axis) between train and validation
    "split_seed": 42,
}


def num_classes(ds: str) -> int:
    return len(DATASETS[ds]["class_names"])
