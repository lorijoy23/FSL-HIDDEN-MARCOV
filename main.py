"""
main.py
================================================================
Entry point for the Original and Enhanced Filipino Sign Language
(FSL) alphabet recognition systems.

ORIGINAL HMM
------------
The original system uses:
- Discrete emissions
- Standard Baum-Welch
- Standard Viterbi

ENHANCED GMM-HMM
----------------
The proposed enhanced system uses:
- 129-D continuous hand features
- State-specific GMM emissions
- Forward-backward computation
- Baum-Welch re-estimation
- Laplace-smoothed transition probabilities
- Covariance regularization
- Adaptive temporal-weighted Viterbi
- Confidence estimation
- Temporal majority-vote smoothing

The original and enhanced systems use separate datasets and
model directories so that the baseline is not overwritten.

================================================================
"""

import argparse


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Filipino Sign Language recognition using "
            "Original HMM and Enhanced GMM-HMM."
        )
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    # ==========================================================
    # ORIGINAL HMM COMMANDS
    # ==========================================================

    # ----------------------------------------------------------
    # Original: Collect
    # ----------------------------------------------------------

    p_collect = sub.add_parser(
        "collect",
        help="Record training samples for the original HMM."
    )

    p_collect.add_argument(
        "--letter",
        required=True,
        help="FSL letter, e.g. A"
    )

    p_collect.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Number of new samples"
    )

    p_collect.add_argument(
        "--frames",
        type=int,
        default=20,
        help="Frames per sample"
    )

    p_collect.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Camera index"
    )

    p_collect.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Original dataset directory"
    )

    # ----------------------------------------------------------
    # Original: Prepare
    # ----------------------------------------------------------

    p_prepare = sub.add_parser(
        "prepare",
        help="Convert original image/video dataset."
    )

    p_prepare.add_argument(
        "--input",
        default="dataset_raw",
        help="Input raw dataset"
    )

    p_prepare.add_argument(
        "--output",
        default="dataset",
        help="Output dataset directory"
    )

    # ----------------------------------------------------------
    # Original: Train
    # ----------------------------------------------------------

    p_train = sub.add_parser(
        "train",
        help="Train the original discrete HMM."
    )

    p_train.add_argument(
        "--states",
        type=int,
        default=4,
        help="Hidden states per letter HMM"
    )

    p_train.add_argument(
        "--clusters",
        type=int,
        default=48,
        help="Codebook size"
    )

    p_train.add_argument(
        "--iters",
        type=int,
        default=30,
        help="Baum-Welch iterations"
    )

    p_train.add_argument(
        "--dataset-dir",
        default="dataset"
    )

    p_train.add_argument(
        "--models-dir",
        default="models"
    )

    # ----------------------------------------------------------
    # Original: Run
    # ----------------------------------------------------------

    p_run = sub.add_parser(
        "run",
        help="Run original real-time recognition."
    )

    p_run.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Camera index"
    )

    p_run.add_argument(
        "--models-dir",
        default="models"
    )

    # ----------------------------------------------------------
    # Original: Demo
    # ----------------------------------------------------------

    p_demo = sub.add_parser(
        "demo",
        help="Generate original-HMM thesis evidence."
    )

    p_demo.add_argument(
        "--models-dir",
        default="models"
    )

    p_demo.add_argument(
        "--dataset-dir",
        default="dataset"
    )

    p_demo.add_argument(
        "--out-dir",
        default="output"
    )

    # ==========================================================
    # ENHANCED GMM-HMM COMMANDS
    # ==========================================================

    # ----------------------------------------------------------
    # Enhanced: Collect
    # ----------------------------------------------------------

    p_ecollect = sub.add_parser(
        "enhanced-collect",
        help="Record enhanced 129-D FSL training sequences."
    )

    p_ecollect.add_argument(
        "--letter",
        required=True,
        help="FSL letter, e.g. A"
    )

    p_ecollect.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Number of samples to collect"
    )

    p_ecollect.add_argument(
        "--frames",
        type=int,
        default=30,
        help="Frames per sequence"
    )

    p_ecollect.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Camera index"
    )

    p_ecollect.add_argument(
        "--dataset-dir",
        default="dataset_enhanced",
        help="Enhanced dataset directory"
    )

    # ----------------------------------------------------------
    # Enhanced: Prepare
    # ----------------------------------------------------------

    p_eprepare = sub.add_parser(
        "enhanced-prepare",
        help="Convert raw images/videos to 129-D sequences."
    )

    p_eprepare.add_argument(
        "--input",
        default="dataset_raw",
        help="Raw image/video dataset"
    )

    p_eprepare.add_argument(
        "--output",
        default="dataset_enhanced",
        help="Enhanced dataset directory"
    )

    # ----------------------------------------------------------
    # Enhanced: Train
    # ----------------------------------------------------------

    p_etrain = sub.add_parser(
        "enhanced-train",
        help="Train the enhanced GMM-HMM."
    )

    p_etrain.add_argument(
        "--states",
        type=int,
        default=5,
        help="Number of hidden states"
    )

    p_etrain.add_argument(
        "--mixtures",
        type=int,
        default=3,
        help="Number of Gaussian mixtures per state"
    )

    p_etrain.add_argument(
        "--iters",
        type=int,
        default=20,
        help="Baum-Welch iterations"
    )

    p_etrain.add_argument(
        "--dataset-dir",
        default="dataset_enhanced",
        help="Enhanced dataset directory"
    )

    p_etrain.add_argument(
        "--models-dir",
        default="models_enhanced",
        help="Enhanced model directory"
    )

    p_etrain.add_argument(
        "--laplace",
        type=float,
        default=1e-3,
        help="Laplace smoothing epsilon"
    )

    p_etrain.add_argument(
        "--covariance-floor",
        type=float,
        default=1e-4,
        help="Minimum covariance value"
    )

    # ----------------------------------------------------------
    # Enhanced: Run
    # ----------------------------------------------------------

    p_erun = sub.add_parser(
        "enhanced-run",
        help="Run enhanced real-time GMM-HMM recognition."
    )

    p_erun.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Camera index"
    )

    p_erun.add_argument(
        "--models-dir",
        default="models_enhanced",
        help="Enhanced model directory"
    )

    # Side-by-side comparison
    p_compare = sub.add_parser("compare", help="Run both models on one webcam feed.")
    p_compare.add_argument("--cam", type=int, default=0)
    p_compare.add_argument("--original-models-dir", default="models")
    p_compare.add_argument("--enhanced-models-dir", default="models_enhanced")
    p_compare.add_argument("--log", default="comparison_results.csv")

    # ==========================================================
    # PARSE ARGUMENTS
    # ==========================================================

    args = parser.parse_args()

    # ==========================================================
    # ORIGINAL HMM
    # ==========================================================

    if args.command == "collect":

        from data_collector import collect_for_letter

        collect_for_letter(
            args.letter,
            dataset_dir=args.dataset_dir,
            n_samples=args.samples,
            frames_per_sample=args.frames,
            cam_index=args.cam,
        )

    elif args.command == "prepare":

        from prepare_dataset import prepare_dataset

        prepare_dataset(
            input_dir=args.input,
            output_dir=args.output
        )

    elif args.command == "train":

        from train import train_all_letters

        train_all_letters(
            dataset_dir=args.dataset_dir,
            n_states=args.states,
            n_clusters=args.clusters,
            n_iter=args.iters,
            models_dir=args.models_dir,
        )

    elif args.command == "run":

        from recognizer import run_recognition

        run_recognition(
            models_dir=args.models_dir,
            cam_index=args.cam
        )

    elif args.command == "demo":

        from demo_problems import run_demo

        run_demo(
            models_dir=args.models_dir,
            dataset_dir=args.dataset_dir,
            out_dir=args.out_dir
        )

    # ==========================================================
    # ENHANCED GMM-HMM
    # ==========================================================

    elif args.command == "enhanced-collect":

        from enhanced_data_collector import collect_for_letter

        print()
        print("=" * 60)
        print("ENHANCED FSL DATA COLLECTION")
        print("=" * 60)
        print(f"Letter       : {args.letter.upper()}")
        print(f"Samples      : {args.samples}")
        print(f"Frames/sample: {args.frames}")
        print(f"Dataset      : {args.dataset_dir}")
        print("=" * 60)
        print()

        collect_for_letter(
            args.letter,
            dataset_dir=args.dataset_dir,
            n_samples=args.samples,
            frames_per_sample=args.frames,
            cam_index=args.cam,
        )

    elif args.command == "enhanced-prepare":

        from enhanced_prepare_dataset import prepare_dataset

        print()
        print("=" * 60)
        print("ENHANCED DATASET PREPARATION")
        print("=" * 60)
        print(f"Input : {args.input}")
        print(f"Output: {args.output}")
        print("=" * 60)
        print()

        prepare_dataset(
            input_dir=args.input,
            output_dir=args.output
        )

    elif args.command == "enhanced-train":

        from enhanced_train import train_all_letters

        print()
        print("=" * 60)
        print("ENHANCED GMM-HMM TRAINING")
        print("=" * 60)
        print(f"Dataset          : {args.dataset_dir}")
        print(f"Models           : {args.models_dir}")
        print(f"Hidden states    : {args.states}")
        print(f"GMM mixtures     : {args.mixtures}")
        print(f"Iterations       : {args.iters}")
        print(f"Laplace epsilon  : {args.laplace}")
        print(f"Covariance floor : {args.covariance_floor}")
        print("=" * 60)
        print()

        train_all_letters(
            dataset_dir=args.dataset_dir,
            n_states=args.states,
            n_mixtures=args.mixtures,
            n_iter=args.iters,
            models_dir=args.models_dir,
            laplace_epsilon=args.laplace,
            covariance_floor=args.covariance_floor,
        )

    elif args.command == "compare":
        from comparison_recognizer import compare
        compare(args.cam, args.original_models_dir, args.enhanced_models_dir, args.log)

    elif args.command == "enhanced-run":

        from enhanced_recognizer import run_recognition

        print()
        print("=" * 60)
        print("ENHANCED FSL GMM-HMM RECOGNITION")
        print("=" * 60)
        print(f"Models: {args.models_dir}")
        print(f"Camera: {args.cam}")
        print("=" * 60)
        print()

        run_recognition(
            models_dir=args.models_dir,
            cam_index=args.cam
        )


if __name__ == "__main__":
    main()
