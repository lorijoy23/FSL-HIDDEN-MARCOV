"""
main.py
================================================================
Entry point for the Original-HMM Filipino Sign Language (FSL)
alphabet recognition simulation.

This project intentionally uses ONLY the standard/original Hidden
Markov Model (discrete emissions, un-smoothed Baum-Welch, un-weighted
Viterbi) so that its real-world limitations can be observed and used
as evidence for Chapter 1 (Statement of the Problem) of the thesis:

    Problem 1 - Emission probability ambiguity between visually
                similar FSL gestures.
    Problem 2 - Unstable/biased parameter estimation from limited or
                imbalanced training data.
    Problem 3 - Hidden-state decoding difficulties from gesture
                speed/timing variation.

--------------------------------------------------------------
USAGE (Option A: record data yourself with the webcam)
--------------------------------------------------------------
1) Collect training data for each letter (repeat for A-Z):
     python main.py collect --letter A --samples 15 --frames 20

--------------------------------------------------------------
USAGE (Option B: use your own existing dataset)
--------------------------------------------------------------
1) Put your dataset in dataset_raw/<LETTER>/<image_or_video files>
   then convert it into the required format:
     python main.py prepare --input dataset_raw --output dataset

--------------------------------------------------------------
Then, regardless of which option you used:
--------------------------------------------------------------
2) Train one standard HMM per letter (Baum-Welch, no smoothing):
     python main.py train --states 4 --clusters 48 --iters 30

3) Run real-time recognition (webcam + MediaPipe + Forward/Viterbi):
     python main.py run

4) Generate offline evidence figures/reports for the thesis
   (works from the trained models + saved dataset, no webcam needed):
     python main.py demo
"""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Original HMM Filipino Sign Language recognition simulation "
                    "(thesis problem-demonstration tool)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="Record training samples for one letter")
    p_collect.add_argument("--letter", required=True, help="FSL letter, e.g. A")
    p_collect.add_argument("--samples", type=int, default=15, help="Number of new samples")
    p_collect.add_argument("--frames", type=int, default=20, help="Frames per sample")
    p_collect.add_argument("--cam", type=int, default=0, help="Camera index")
    p_collect.add_argument("--dataset-dir", default="dataset")

    p_prepare = sub.add_parser(
        "prepare", help="Convert your own image/video dataset into the required .npy format"
    )
    p_prepare.add_argument("--input", default="dataset_raw",
                            help="Folder with one subfolder per letter (images/videos)")
    p_prepare.add_argument("--output", default="dataset",
                            help="Where to write the converted .npy sequences")

    p_train = sub.add_parser("train", help="Train one standard HMM per letter")
    p_train.add_argument("--states", type=int, default=4, help="Hidden states per letter HMM")
    p_train.add_argument("--clusters", type=int, default=48, help="Codebook size (|V|)")
    p_train.add_argument("--iters", type=int, default=30, help="Baum-Welch iterations")
    p_train.add_argument("--dataset-dir", default="dataset")
    p_train.add_argument("--models-dir", default="models")

    p_run = sub.add_parser("run", help="Real-time recognition + word building")
    p_run.add_argument("--cam", type=int, default=0, help="Camera index")
    p_run.add_argument("--models-dir", default="models")

    p_demo = sub.add_parser("demo", help="Generate offline evidence for the thesis")
    p_demo.add_argument("--models-dir", default="models")
    p_demo.add_argument("--dataset-dir", default="dataset")
    p_demo.add_argument("--out-dir", default="output")

    args = parser.parse_args()

    if args.command == "collect":
        from data_collector import collect_for_letter
        collect_for_letter(
            args.letter, dataset_dir=args.dataset_dir,
            n_samples=args.samples, frames_per_sample=args.frames,
            cam_index=args.cam,
        )

    elif args.command == "prepare":
        from prepare_dataset import prepare_dataset
        prepare_dataset(input_dir=args.input, output_dir=args.output)

    elif args.command == "train":
        from train import train_all_letters
        train_all_letters(
            dataset_dir=args.dataset_dir, n_states=args.states,
            n_clusters=args.clusters, n_iter=args.iters,
            models_dir=args.models_dir,
        )

    elif args.command == "run":
        from recognizer import run_recognition
        run_recognition(models_dir=args.models_dir, cam_index=args.cam)

    elif args.command == "demo":
        from demo_problems import run_demo
        run_demo(models_dir=args.models_dir, dataset_dir=args.dataset_dir,
                  out_dir=args.out_dir)


if __name__ == "__main__":
    main()
