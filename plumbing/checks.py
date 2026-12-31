"""Checks that stop a run when the split would leak or be unfair. Supplied code, written by Claude."""
from plumbing.labels import video


def check_split(split, fold_videos):
    """Raise ValueError unless the split is safe to train on."""
    a, b, test = (split[k] for k in ("a_train", "b_train", "test"))
    fold = set(fold_videos)
    for name, frames in split.items():
        if not frames:
            raise ValueError(f"{name} is empty")
        if len(set(frames)) != len(frames):
            raise ValueError(f"{name} repeats a frame")
    leaked = sorted({video(f) for f in a} & fold)
    if leaked:
        raise ValueError(f"version A trains on test videos: {leaked}")
    for name, frames in (("a_train", a), ("b_train", b)):
        shared = set(frames) & set(test)
        if shared:
            raise ValueError(f"{name} contains {len(shared)} test frames")
    if len(a) != len(b):
        raise ValueError(f"A has {len(a)} training frames but B has {len(b)}")
    if {video(f) for f in test} != fold:
        raise ValueError("the test frames do not cover exactly the fold's videos")
    if not fold <= {video(f) for f in b}:
        raise ValueError("version B has not seen every test video")
