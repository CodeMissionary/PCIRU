import argparse
import os
import shutil


def split_by_patient(feat_root, source_name="train", target_name="train_split_by_patient", copy=False):
    source_folder = os.path.join(feat_root, source_name)
    target_folder_base = os.path.join(feat_root, target_name)

    if not os.path.isdir(source_folder):
        raise FileNotFoundError(source_folder)

    os.makedirs(target_folder_base, exist_ok=True)

    moved = 0
    skipped = 0
    for filename in sorted(os.listdir(source_folder)):
        source_file = os.path.join(source_folder, filename)
        if not os.path.isfile(source_file):
            skipped += 1
            continue

        patient_id = filename.split("-")[0]
        target_folder = os.path.join(target_folder_base, patient_id)
        os.makedirs(target_folder, exist_ok=True)

        target_file = os.path.join(target_folder, filename)
        if os.path.exists(target_file):
            skipped += 1
            continue

        if copy:
            shutil.copy2(source_file, target_file)
        else:
            shutil.move(source_file, target_file)
        moved += 1

    print("feat_root:", feat_root)
    print("source:", source_folder)
    print("target:", target_folder_base)
    print("mode:", "copy" if copy else "move")
    print("processed:", moved)
    print("skipped:", skipped)


def main():
    parser = argparse.ArgumentParser(description="Split train H5 files into patient folders.")
    parser.add_argument("--feat-root", default="data/all_data_fixed")
    parser.add_argument("--source-name", default="train")
    parser.add_argument("--target-name", default="train_split_by_patient")
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()

    split_by_patient(
        feat_root=args.feat_root,
        source_name=args.source_name,
        target_name=args.target_name,
        copy=args.copy,
    )


if __name__ == "__main__":
    main()
