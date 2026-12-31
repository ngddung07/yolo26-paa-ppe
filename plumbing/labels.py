"""Read R2PPE labels, and save or load detections. Supplied code, written by Claude."""
import collections
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = Path(os.environ.get("PPE_ANNOTATIONS", ROOT / "data" / "annotations"))

# Class indices are the COCO category ids minus 1, because YOLO counts from 0.
NAMES = ["Gown_Absent_ga", "Gown_Incomplete_gi", "Gown_Complete_gc", "Glove_Absent_ha", "Glove_Complete_hc",
         "Regular_Mask_Complete_rc", "Mask_Absent_ma", "Mask_Incomplete_mi", "N95_complete_nc", "N95_Strap_s",
         "Face_Shield_Complete_fc", "Face_Shield_Incomplete_fi", "Eyewear_Absent_ea", "Safety_Glasses_sg",
         "Prescription_Glasses_pg", "Goggles_gg", "PAPR_pr", "Head"]
FOCUS = list(range(9))          # gown, glove and mask states: the main result
WEAK = [11, 13, 14, 15, 16]     # in too few videos: report separately
HEAD = 17

# Folds of whole recording days, in date order, 2 or 3 days each (Dung, 30 Dec 2026). The days come from the
# timestamp printed on each video's first and last frame; videos filmed on the same day stay in one fold.
FOLDS = {
    1: ["clinical_simulation_1", "clinical_simulation_2", "clinical_simulation_3",      # 18 Nov 2022
        "clinical_simulation_4", "clinical_simulation_5"],                              # 20 Jan 2023
    2: ["bed_sim_ma",                                                                   # 8 Feb 2023
        "bed_sim_donning_doffing", "move_sim_1",                                        # 17 Feb 2023
        "move_sim_2"],                                                                  # 24 Feb 2023
    3: ["move_sim_3", "move_sim_4",                                                     # 17 Mar 2023
        "move_sim_5",                                                                   # 31 Mar 2023
        "bed_sim_1", "bed_sim_n95"],                                                    # 11 Aug 2023
    4: ["move_sim_papr",                                                                # 17 Oct 2023
        "move_sim_fi", "move_sim_gg", "move_sim_pg", "move_sim_sg",                     # 19 Oct 2023
        "move_sim_6", "move_sim_7"],                                                    # 18 Mar 2024
    5: ["bed_sim_2", "move_sim_8", "move_sim_gg2", "move_sim_papr_gi",                  # 27 Aug 2024
        "bed_sim_3"],                                                                   # 9 Sep 2024
}


def parse(frame):
    """'move_sim_8_519.png' -> ('move_sim_8', 519)"""
    m = re.fullmatch(r"(.+)_(\d+)\.png", frame)
    if not m:
        raise ValueError(f"cannot map {frame!r} to a video")
    return m[1], int(m[2])


def video(frame):
    return parse(frame)[0]


def load_labels(name="combined"):
    """{frame: {"boxes": (G, 4) x1 y1 x2 y2 in pixels, "classes": (G,) in 0..17, "dense": bool, "size": (w, h)}}

    Boxes with zero width or height are dropped.
    """
    data = json.loads((ANNOTATIONS / f"{name}.json").read_text(encoding="utf-8"))
    if [c["name"] for c in sorted(data["categories"], key=lambda c: c["id"])] != NAMES:
        raise ValueError("the class list differs from the audited dataset")
    rows = collections.defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if w > 0 and h > 0:
            rows[a["image_id"]].append((x, y, x + w, y + h, a["category_id"] - 1))
    out = {}
    for i in data["images"]:
        r = np.array(rows[i["id"]], float).reshape(-1, 5)
        out[i["file_name"]] = {"boxes": r[:, :4], "classes": r[:, 4].astype(int), "dense": bool(i["isdense"]),
                               "size": (i["width"], i["height"])}
    return out


def to_yolo(boxes, width, height):
    """x1 y1 x2 y2 in pixels -> centre x, centre y, width, height as fractions of the image"""
    x1, y1, x2, y2 = np.asarray(boxes, float).reshape(-1, 4).T
    return np.stack([(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height], axis=1)


def from_yolo(boxes, width, height):
    cx, cy, w, h = np.asarray(boxes, float).reshape(-1, 4).T
    return np.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], axis=1)


def save_detections(path, dets):
    """dets: {frame: {"boxes": (D, 4) x1 y1 x2 y2 in 1920x1080 pixels, "scores": (D,), "classes": (D,)}}"""
    frames = sorted(dets)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frames=np.array(frames), counts=np.array([len(dets[f]["scores"]) for f in frames]),
                        **{k: np.concatenate([np.asarray(dets[f][k]).reshape(-1, *s) for f in frames])
                           for k, s in (("boxes", (4,)), ("scores", ()), ("classes", ()))})


def load_detections(path):
    with np.load(path, allow_pickle=False) as z:
        ends = np.cumsum(z["counts"])[:-1]
        parts = {k: np.split(z[k], ends) for k in ("boxes", "scores", "classes")}
        return {str(f): {k: parts[k][i] for k in parts} for i, f in enumerate(z["frames"])}
