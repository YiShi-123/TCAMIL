"""Evaluate held-out internal patients; no training or model selection."""
from TCAMIL.utils.experiment import (
    prepare_experiment, start_fold, load_fold_model, internal_dataset,
    save_evaluation, summarize,
)
from TCAMIL.utils.metrics import evaluate


def main(argv=None):
    args, records, folds = prepare_experiment('test', argv)
    results = []
    for k in folds:
        fold_dir = start_fold(args, k)
        model, ck, alignment = load_fold_model(args, fold_dir)
        dataset = internal_dataset(args, records, fold_dir, alignment, ck, 'test')
        metrics = evaluate(model, dataset, args.device, ck['label_smoothing'],
                           fold_dir / 'test_predictions.csv')
        results.append(save_evaluation(fold_dir, k, 'test', metrics))
    summarize(args, results)


if __name__ == '__main__':
    main()
