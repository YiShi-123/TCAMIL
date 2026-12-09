"""Run the existing per-WSI clustering pipeline with TCAMIL defaults."""

import os
import argparse
import numpy as np
import torch

from Config import Config
from Logging import create_log_file


def str2bool(s: str) -> bool:
    if s.lower() in {'yes', 'true', 't', '1'}:
        return True
    if s.lower() in {'no', 'false', 'f', '0'}:
        return False
    raise argparse.ArgumentTypeError('Expected a boolean value.')


def resolve_gpu_ids(gpu_ids_str):
    """Parse gpu_ids string, validate against available hardware, return list of valid ints."""
    if not torch.cuda.is_available():
        print("No CUDA GPUs available.")
        return []

    available = torch.cuda.device_count()
    requested = [int(x.strip()) for x in gpu_ids_str.split(",")]
    valid = [g for g in requested if 0 <= g < available]
    invalid = [g for g in requested if g not in valid]

    if invalid:
        print(f"Warning: GPU IDs {invalid} out of range (available: 0-{available - 1}), ignoring.")

    for g in valid:
        print(f"  GPU {g}: {torch.cuda.get_device_name(g)}")

    return valid


def run(config, gpu_ids, log_file):
    from Parallel_processing_handler import (
        process_all_input_folders_parallel, process_all_input_folders_serial,
    )
    if gpu_ids:
        device = torch.device('cuda')
        process_all_input_folders_parallel(config, device, log_file, gpu_ids)
    else:
        device = torch.device('cpu')
        process_all_input_folders_serial(config, device, log_file)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input_path', required=True, help='Directory containing one patch folder per WSI')
    parser.add_argument('--output_path', required=True, help='Local clustering output directory')
    parser.add_argument('--feature_ext', default='ae_crc')
    parser.add_argument('--model', default=None, help='AE_CRC.pth path; defaults to Encoders/AE_CRC.pth')
    parser.add_argument('--gpu_ids', default='0', help='Visible CUDA device indices, e.g. 0,1')
    parser.add_argument('--device', default='all_gpus', choices=['all_gpus', 'cpu'])
    parser.add_argument('--use_gpu_clustering', type=str2bool, default=True,
                        help='Use optional cuML PCA; spectral clustering remains on CPU')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Image-loader workers: default 4 on CUDA / 2 on CPU; 0 uses the main process')
    parser.add_argument('--dim_reduce', type=int, default=256)
    parser.add_argument('--distance_groups', type=int, default=5)
    parser.add_argument('--sample_percentage', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42,
                        help='Feature-stage seed; local PCA/spectral routines retain seed 42')
    parser.add_argument('--store_features', type=str2bool, default=True,
                        help='Keep features/assignments required by global clustering')
    parser.add_argument('--store_clusters', type=str2bool, default=False)
    parser.add_argument('--store_plots', type=str2bool, default=False)
    parser.add_argument('--store_samples', type=str2bool, default=False)
    parser.add_argument('--store_samples_group_wise', type=str2bool, default=False)
    parser.add_argument('--test_mode', type=str2bool, default=False)
    parser.add_argument('--batch_size_wsi', type=int, default=10)
    args = parser.parse_args(argv)
    if args.num_workers is not None and args.num_workers < 0:
        parser.error('--num_workers must be nonnegative.')
    if min(args.batch_size, args.dim_reduce, args.distance_groups, args.batch_size_wsi) < 1:
        parser.error('Batch sizes, PCA dimension and distance_groups must be positive.')
    if not 0 < args.sample_percentage <= 1:
        parser.error('--sample_percentage must be in (0, 1].')

    # Validate input
    if not os.path.isdir(args.input_path):
        parser.error(f"Input directory not found: {args.input_path}")

    input_folders = [
        f for f in os.listdir(args.input_path)
        if os.path.isdir(os.path.join(args.input_path, f))
    ]
    if not input_folders:
        parser.error('No WSI folders found in --input_path.')

    sample_dir = os.path.join(args.input_path, input_folders[0])
    n_patches = sum(1 for f in os.listdir(sample_dir) if f.endswith(('.png', '.jpg', '.jpeg')))
    print(f"Found {len(input_folders)} WSIs. '{input_folders[0]}' has {n_patches} patches.")

    # Check the selected adapter before starting per-slide workers.
    from Feature_extraction import get_encoder_class
    get_encoder_class(args.feature_ext)
    if args.feature_ext.lower() == 'ae_crc':
        args.model = args.model or os.path.join(os.path.dirname(__file__), 'Encoders', 'AE_CRC.pth')
        args.model = os.path.abspath(os.path.expanduser(args.model))
        if not os.path.isfile(args.model):
            parser.error('AE-CRC checkpoint missing. Extract the upstream AE_CRC.zip and pass --model; see README.md.')

    os.makedirs(args.output_path, exist_ok=True)

    # Seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # WSI selection
    selected = input_folders[:args.batch_size_wsi] if args.test_mode else input_folders
    print(f"{'Test' if args.test_mode else 'Full'} mode: processing {len(selected)} WSIs.")

    config = Config(
        input_path=args.input_path,
        selected_input_folders=','.join(selected),
        sub_folders=None,
        output_path=args.output_path,
        process_all=False,
        batch_size=args.batch_size,
        device=args.device,
        feature_ext=args.feature_ext,
        dim_reduce=args.dim_reduce,
        num_distance_groups=args.distance_groups,
        sample_percentage=args.sample_percentage,
        store_features=args.store_features,
        store_clusters=args.store_clusters,
        store_plots=args.store_plots,
        store_samples=args.store_samples,
        store_samples_group_wise=args.store_samples_group_wise,
        use_gpu_clustering=args.use_gpu_clustering,
        model_path=args.model,
        num_workers=args.num_workers,
    )

    log_file = os.path.join(args.output_path, 'Summary.csv')
    create_log_file(config, log_file)

    if args.device == 'cpu':
        gpu_ids = []
    elif args.gpu_ids is not None:
        gpu_ids = resolve_gpu_ids(args.gpu_ids)
    elif args.device == 'all_gpus' and torch.cuda.is_available():
        gpu_ids = list(range(torch.cuda.device_count()))
        for g in gpu_ids:
            print(f"  GPU {g}: {torch.cuda.get_device_name(g)}")
    else:
        gpu_ids = []

    run(config, gpu_ids, log_file)

    print(f"\nDone. Results at {args.output_path}/Summary.csv")


if __name__ == "__main__":
    main()
