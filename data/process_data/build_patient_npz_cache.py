import argparse
import os
from tqdm import tqdm

try:
    from data.process_data.cached_feature_dataset import build_cache_from_h5_dir
except ModuleNotFoundError:
    from cached_feature_dataset import build_cache_from_h5_dir


def build_train_by_patient(src_root, out_root, stride, max_frames):
    train_src = os.path.join(src_root, "train_split_by_patient")
    train_out = os.path.join(out_root, "train_split_by_patient")
    os.makedirs(train_out, exist_ok=True)

    patients = sorted(
        d for d in os.listdir(train_src)
        if os.path.isdir(os.path.join(train_src, d))
    )
    total = 0
    for patient in tqdm(patients, desc="cache train patients"):
        src_dir = os.path.join(train_src, patient)
        out_dir = os.path.join(train_out, patient)
        cache_path = os.path.join(out_dir, "X.npy")
        if os.path.exists(cache_path):
            continue
        count, shape = build_cache_from_h5_dir(
            src_dir,
            out_dir,
            stride=stride,
            max_frames=max_frames,
            recursive=False,
        )
        total += count
        tqdm.write(f"{patient}: count={count}, X_shape={shape}")
    return total


def build_flat_split(src_root, out_root, split, stride, max_frames):
    src_dir = os.path.join(src_root, split)
    out_dir = os.path.join(out_root, split)
    cache_path = os.path.join(out_dir, "X.npy")
    if os.path.exists(cache_path):
        return 0
    count, shape = build_cache_from_h5_dir(
        src_dir,
        out_dir,
        stride=stride,
        max_frames=max_frames,
        recursive=False,
    )
    print(f"{split}: count={count}, X_shape={shape}")
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", default="data/all_data_fixed")
    parser.add_argument("--out-root", default="data/all_data_cache_s4")
    parser.add_argument("--temporal-stride", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    print("src_root:", args.src_root)
    print("out_root:", args.out_root)
    print("temporal_stride:", args.temporal_stride)
    print("max_frames:", args.max_frames)

    total_train = build_train_by_patient(
        args.src_root,
        args.out_root,
        args.temporal_stride,
        args.max_frames,
    )
    total_val = build_flat_split(args.src_root, args.out_root, "validation", args.temporal_stride, args.max_frames)
    total_test = build_flat_split(args.src_root, args.out_root, "test", args.temporal_stride, args.max_frames)

    print("done")
    print("new train cached samples:", total_train)
    print("new validation cached samples:", total_val)
    print("new test cached samples:", total_test)


if __name__ == "__main__":
    main()
