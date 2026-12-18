import argparse

from sp_ar.fid import FID_RESOURCES, compute_fid


def main():
    parser = argparse.ArgumentParser(description="Compute FID and Inception Score for a folder of images.")
    parser.add_argument("--sample_batch", required=True)
    parser.add_argument("--ref_batch", help="GT image directory for rFID. Takes precedence over --ref_train_npz.")
    parser.add_argument("--ref_train_npz", default=str(FID_RESOURCES / "jit_in256_stats.npz"),
                        help="JiT reference statistics for gFID (default: 256px).")
    parser.add_argument("--txt_path", help="Optional text file for FID/IS results")
    args = parser.parse_args()

    if args.ref_batch is not None:
        metric_name, reference = "rFID", f"ref batch: {args.ref_batch}"
        fid, inception_score = compute_fid(args.sample_batch, ref_folder=args.ref_batch)
    else:
        metric_name, reference = "gFID", f"ref_train_npz: {args.ref_train_npz}"
        fid, inception_score = compute_fid(args.sample_batch, fid_statistics_file=args.ref_train_npz)

    if args.txt_path is not None:
        with open(args.txt_path, "a", encoding="utf-8") as f:
            print(f"{reference}, sample batch: {args.sample_batch}", file=f)
            print("Inception Score:", inception_score, file=f)
            print(f"{metric_name}:", fid, file=f)
            f.write("\n")

    print(f"{metric_name}: {fid}, IS: {inception_score}")


if __name__ == "__main__":
    main()
