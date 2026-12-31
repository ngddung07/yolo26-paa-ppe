"""Stage 2: build a fair seen-video versus unseen-video comparison."""
import numpy as np
from collections import defaultdict

from plumbing.labels import video

def make_split(frames, fold_videos, seed):
    rng = np.random.default_rng(seed)
    A = []
    test_frames = defaultdict(list)

    for frame in frames:
        vid = video(frame)
        if not vid in fold_videos:
            A.append(frame)
        else:
            test_frames[vid].append(frame)
    A = sorted(A)
    test_frames = sorted(test_frames.items())
    B = []
    test = []
    for vid, frame_arr in test_frames:
        frame_arr = sorted(frame_arr)
        frame_count = len(frame_arr)
        split_idx = frame_count//2
        seen = list(rng.choice(frame_arr, size = split_idx, replace=False))
        unseen = list(frame for frame in frame_arr if frame not in seen)
        B += seen
        test += unseen
    n = len(A) - len(B)
    B += list(rng.choice(A, size=n, replace=False))
    return {"a_train": A, "b_train": B, "test": test}
    

def bootstrap_interval(differences, resamples, seed):
    rng = np.random.default_rng(seed)
    V = len(differences)
    sampled_diff = rng.choice(differences, size=V*resamples, replace=True).reshape(resamples, V)
    avg_diff = sampled_diff.mean(axis=1)
    confidence_interval = np.quantile(avg_diff, [0.025, 0.975])
    return np.array(differences).mean(), confidence_interval[0], confidence_interval[1]

