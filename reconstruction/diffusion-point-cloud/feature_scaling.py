"""Scale decoded Diffusion AE features using held-out training predictions."""

import os
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from bdpy.dataform import DecodedFeatures, Features, save_array


DECODED_EXPERIMENTS = (
    'train-3d-natural-objects_rep3_test-3d-natural-objects_rep8_fmap_fmriprep_5000voxel_fastl2lir_alpha5000',
    'train-3d-natural-objects_rep3_test-3d-artificial-objects-image_rep8_fmap_fmriprep_5000voxel_fastl2lir_alpha5000',
    'train-3d-natural-objects_rep3_test-3d-artificial-objects-rds_rep8_fmap_fmriprep_5000voxel_fastl2lir_alpha5000',
    'train-3d-natural-objects_rep3_test-3d-contour-matched-rds-horizontal-shape-variants_rep8_fmap_fmriprep_5000voxel_fastl2lir_alpha5000',
    'train-3d-natural-objects_rep3_test-3d-contour-matched-rds-thin-tilt-variants_rep8_fmap_fmriprep_5000voxel_fastl2lir_alpha5000',
)
SCALED_SUFFIX = '_scaled_traincvstd'
NETWORK = 'diffusion_point_cloud'
SOURCE_LAYER = 'shape_latent'
TRAIN_CV_EXPERIMENT = 'train-3d-natural-objects_rep3_fmap_fmriprep_5000voxel_allunits_fastl2lir_alpha5000'


def feature_scaling(dec_feat, train_feat, train_feat_cv, output_dir):
    """Apply the AtlasNet scaling formula to the Diffusion AE latent vectors.

    As in reconstruction/atlasnet/feature_scaling.py, the standard deviation of
    the true training features uses ddof=1 and pooled CV predictions use ddof=0.
    """
    dec_feat = Path(dec_feat)
    output_dir = Path(output_dir)
    train_features = Features(str(train_feat))
    decoded_features = DecodedFeatures(str(dec_feat))
    cv_features = DecodedFeatures(str(train_feat_cv))
    layer = SOURCE_LAYER

    train_labels = set(train_features.labels)
    if len(train_labels) < 2 or layer not in train_features.layers:
        raise ValueError(f'{train_feat}: expected at least two training {layer} features')
    train_mean = train_features.statistic(layer=layer, statistic='mean').squeeze(axis=0)
    train_std = train_features.statistic(layer=layer, statistic='std').squeeze(axis=0)
    if train_mean.ndim != 1 or train_std.shape != train_mean.shape:
        raise ValueError(f'{train_feat}: expected vector statistics for {layer}')
    if not np.isfinite(train_mean).all() or not np.isfinite(train_std).all():
        raise ValueError(f'{train_feat}: non-finite training statistics for {layer}')
    if layer not in decoded_features.layers:
        raise ValueError(f'{dec_feat}: missing decoded layer {layer}')
    if layer not in cv_features.layers:
        raise ValueError(f'{train_feat_cv}: missing CV layer {layer}')

    for subject, roi in product(decoded_features.subjects, decoded_features.rois):
        if not (dec_feat / layer / subject / roi).is_dir():
            continue

        context = f'{layer}/{subject}/{roi}'
        predictions = decoded_features.get(layer=layer, subject=subject, roi=roi)
        labels = decoded_features.selected_label
        if predictions.shape != (len(labels), train_mean.size):
            raise ValueError(f'{dec_feat}: unexpected decoded feature shape {predictions.shape} for {context}')
        target_dir = output_dir / layer / subject / roi
        if all((target_dir / (label + '.mat')).is_file() for label in labels):
            continue

        try:
            cv_predictions = cv_features.get(layer=layer, subject=subject, roi=roi)
        except RuntimeError as exc:
            raise ValueError(f'{train_feat_cv}: could not load CV predictions for {context}') from exc
        cv_labels = cv_features.selected_label
        if cv_predictions.shape != (len(cv_labels), train_mean.size):
            raise ValueError(f'{train_feat_cv}: unexpected CV feature shape {cv_predictions.shape} for {context}')
        if len(cv_labels) != len(train_labels) or set(cv_labels) != train_labels:
            raise ValueError(f'{train_feat_cv}: expected one held-out prediction per training label for {context}')

        with np.errstate(over='ignore', invalid='ignore'):
            cv_std = np.std(cv_predictions, axis=0)
        if not np.isfinite(cv_std).all() or np.any(cv_std <= 0):
            raise ValueError(f'{train_feat_cv}: zero or non-finite CV standard deviation for {context}')

        with np.errstate(over='ignore', invalid='ignore'):
            scaled = ((predictions - train_mean) * (train_std / cv_std) + train_mean).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError(f'{dec_feat}: non-finite scaled features for {context}')

        target_dir.mkdir(parents=True, exist_ok=True)
        for label, feature in zip(labels, scaled):
            output_file = target_dir / (label + '.mat')
            if output_file.is_file():
                continue
            # Publish a complete MAT file so a later run can safely skip it.
            with TemporaryDirectory(dir=target_dir) as temp_dir:
                temp_file = Path(temp_dir) / output_file.name
                save_array(str(temp_file), feature[np.newaxis], key='feat', dtype=np.float32, sparse=False)
                os.replace(temp_file, output_file)
            print(f'Saved {output_file}')


def main():
    data_dir = Path(__file__).resolve().parents[2] / 'data'
    decoded_root = data_dir / 'decoded-features'
    train_feat = data_dir / 'features' / 'train-3d-natural-objects' / NETWORK
    train_feat_cv = decoded_root / TRAIN_CV_EXPERIMENT / NETWORK

    for experiment in DECODED_EXPERIMENTS:
        dec_feat = decoded_root / experiment / NETWORK
        if not dec_feat.is_dir():
            print(f'{dec_feat} does not exist. Skipped.')
            continue

        output_dir = decoded_root / (experiment + SCALED_SUFFIX) / NETWORK
        feature_scaling(dec_feat, train_feat, train_feat_cv, output_dir)


if __name__ == '__main__':
    main()
