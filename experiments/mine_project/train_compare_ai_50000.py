from pathlib import Path
import json
import time
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'adaptive_training_dataset_50000.csv'
LABELS_OUT = ROOT / 'adaptive_training_labels_50000.csv'
COMPARISON_OUT = ROOT / 'ai_model_comparison_50000.csv'
PREDICTIONS_OUT = ROOT / 'ai_validation_predictions_50000.csv'
MODEL_OUT = ROOT / 'adaptive_modulation_model_best_50000.pkl'
MATRIX_OUT = ROOT / 'ai_confusion_matrix_best_50000.csv'

BER_LIMIT = 0.001
EXPECTED_CONDITIONS = 500
TRIALS = 20
MODULATIONS = {'BPSK': 1, 'QPSK': 2, '8PSK': 3, '16QAM': 4, '64QAM': 6}
CLASS_NAMES = list(MODULATIONS) + ['NO_RELIABLE_MODULATION']
FEATURES = ['estimated_snr_db', 'estimated_noise_power']
RANDOM_SEED = 42


def load_and_label():
    if not INPUT.is_file():
        raise FileNotFoundError(f'Dataset not found: {INPUT}')
    df = pd.read_csv(INPUT)
    required = ['configured_noise_voltage', 'trial', 'modulation', 'ber'] + FEATURES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f'Missing CSV columns: {missing}')
    if len(df) != EXPECTED_CONDITIONS * TRIALS * len(MODULATIONS):
        raise ValueError(f'Expected 50000 rows, found {len(df)}')
    if df[required].isna().any().any():
        raise ValueError('Dataset contains missing values')
    if not np.isfinite(df[['ber'] + FEATURES + ['configured_noise_voltage']].to_numpy(dtype=float)).all():
        raise ValueError('Dataset contains non-finite values')
    if ((df.ber < 0) | (df.ber > 1)).any():
        raise ValueError('BER must be between zero and one')
    if set(df.modulation.unique()) != set(MODULATIONS):
        raise ValueError('Unexpected or missing modulation name')
    if df.duplicated(['configured_noise_voltage', 'trial', 'modulation']).any():
        raise ValueError('Duplicate noise/trial/modulation records')
    if df.configured_noise_voltage.nunique() != EXPECTED_CONDITIONS:
        raise ValueError('Expected 500 distinct channel conditions')

    rows = []
    for noise, group in df.groupby('configured_noise_voltage', sort=True):
        if set(group.trial.astype(int)) != set(range(1, TRIALS + 1)):
            raise ValueError(f'Incomplete trial IDs at noise={noise}')
        reliable = {}
        for mod, bits in MODULATIONS.items():
            values = group.loc[group.modulation == mod, 'ber']
            if len(values) != TRIALS:
                raise ValueError(f'Incomplete BER results: {noise}, {mod}')
            reliable[mod] = bool(values.max() <= BER_LIMIT)
        selected = max((m for m in MODULATIONS if reliable[m]), key=MODULATIONS.get, default='NO_RELIABLE_MODULATION')
        for trial, trial_data in group.groupby('trial'):
            row = {'channel_condition': float(noise), 'trial': int(trial),
                   'estimated_snr_db': float(trial_data.estimated_snr_db.mean()),
                   'estimated_noise_power': float(trial_data.estimated_noise_power.mean()),
                   'selected_modulation': selected}
            for mod in MODULATIONS:
                row[f'reliable_{mod}'] = reliable[mod]
            rows.append(row)
    labels = pd.DataFrame(rows)
    if len(labels) != EXPECTED_CONDITIONS * TRIALS:
        raise ValueError('Label generation produced unexpected number of rows')
    labels.to_csv(LABELS_OUT, index=False)
    return labels


def make_models():
    return {
        'Decision Tree': DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=RANDOM_SEED),
        'Random Forest': RandomForestClassifier(n_estimators=180, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_SEED),
        'Extra Trees': ExtraTreesClassifier(n_estimators=180, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_SEED),
        'Gradient Boosting': HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15, learning_rate=0.07, l2_regularization=1.0, random_state=RANDOM_SEED),
        'SVM': make_pipeline(StandardScaler(), SVC(C=10.0, kernel='rbf', gamma='scale')),
    }


def score_predictions(rows, predicted):
    pred = np.asarray(predicted)
    actual = rows.selected_modulation.to_numpy()
    unsafe = np.zeros(len(rows), dtype=bool)
    for mod in MODULATIONS:
        mask = pred == mod
        unsafe[mask] = ~rows.loc[mask, f'reliable_{mod}'].to_numpy(dtype=bool)
    # Conservative decisions are not counted as unsafe, but can lower accuracy.
    return {
        'accuracy': float(accuracy_score(actual, pred)),
        'unsafe_count': int(unsafe.sum()),
        'unsafe_rate': float(unsafe.mean()),
        '8psk_recall': float(((pred == '8PSK') & (actual == '8PSK')).sum() / max((actual == '8PSK').sum(), 1)),
        '8psk_support': int((actual == '8PSK').sum()),
        'unsafe_mask': unsafe,
    }


def main():
    started = time.time()
    print('=' * 72)
    print(' AI TRAINING AND COMPARISON: 50,000 GNU RADIO EXPERIMENTS')
    print('=' * 72)
    labels = load_and_label()
    print(f'Loaded 50,000 records; created {len(labels)} labelled samples')
    print('Distinct conditions per class:')
    print(labels.groupby('selected_modulation').channel_condition.nunique().reindex(CLASS_NAMES, fill_value=0).to_string())

    # All samples from a given noise condition stay in the same split.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(labels[FEATURES], labels.selected_modulation, labels.channel_condition))
    train = labels.iloc[train_idx].copy()
    test = labels.iloc[test_idx].copy()
    if set(train.channel_condition) & set(test.channel_condition):
        raise RuntimeError('Training/test group leakage')
    print(f'\nTraining: {len(train)} samples; held-out test: {len(test)} samples')
    print('Held-out class counts:')
    print(test.selected_modulation.value_counts().reindex(CLASS_NAMES, fill_value=0).to_string())

    # Compare algorithms using grouped cross-validation on training data only.
    models = make_models()
    folds = GroupKFold(n_splits=5)
    comparison = []
    print('\n===== GROUPED CROSS-VALIDATION (TRAINING PART ONLY) =====')
    for name, estimator in models.items():
        fold_stats = []
        for fold_train, fold_val in folds.split(train[FEATURES], train.selected_modulation, train.channel_condition):
            a, b = train.iloc[fold_train], train.iloc[fold_val]
            model = clone(estimator)
            model.fit(a[FEATURES], a.selected_modulation)
            stats = score_predictions(b, model.predict(b[FEATURES]))
            fold_stats.append(stats)
        mean_acc = float(np.mean([s['accuracy'] for s in fold_stats]))
        mean_unsafe = float(np.mean([s['unsafe_rate'] for s in fold_stats]))
        comparison.append({'model': name, 'cv_accuracy': mean_acc,
                           'cv_unsafe_rate': mean_unsafe,
                           'cv_8psk_recall': float(np.mean([s['8psk_recall'] for s in fold_stats if s['8psk_support'] > 0])) if any(s['8psk_support'] > 0 for s in fold_stats) else np.nan})
        print(f'{name:20s} | Accuracy={mean_acc * 100:6.2f}% | Unsafe={mean_unsafe * 100:6.2f}%')

    comparison_df = pd.DataFrame(comparison).sort_values(['cv_unsafe_rate', 'cv_accuracy'], ascending=[True, False])
    winner_name = str(comparison_df.iloc[0]['model'])
    print(f'\nSelected by cross-validation: {winner_name}')

    # Held-out test is used only after selection. Evaluate all for transparency,
    # but do not use these results to change the selected model.
    print('\n===== HELD-OUT TEST (NOT USED FOR SELECTION) =====')
    predictions = test[['channel_condition', 'trial', 'estimated_snr_db', 'estimated_noise_power', 'selected_modulation']].copy()
    test_results = []
    for name, estimator in models.items():
        model = clone(estimator)
        model.fit(train[FEATURES], train.selected_modulation)
        pred = model.predict(test[FEATURES])
        stats = score_predictions(test, pred)
        test_results.append({'model': name, 'test_accuracy': stats['accuracy'], 'test_unsafe_count': stats['unsafe_count'], 'test_unsafe_rate': stats['unsafe_rate'], 'test_8psk_recall': stats['8psk_recall'], 'test_8psk_support': stats['8psk_support']})
        print(f'{name:20s} | Accuracy={stats["accuracy"] * 100:6.2f}% | Unsafe={stats["unsafe_count"]:3d}/{len(test)} | 8PSK recall={stats["8psk_recall"] * 100:6.2f}% (support {stats["8psk_support"]})')
        if name == winner_name:
            predictions['predicted_modulation'] = pred
            predictions['unsafe_prediction'] = stats['unsafe_mask']
            winner_pred = pred

    result_df = comparison_df.merge(pd.DataFrame(test_results), on='model', validate='one_to_one')
    result_df.to_csv(COMPARISON_OUT, index=False)
    predictions.to_csv(PREDICTIONS_OUT, index=False)
    print(f'\n===== SELECTED MODEL: {winner_name} =====')
    print(classification_report(test.selected_modulation, winner_pred, labels=CLASS_NAMES, zero_division=0))
    matrix = confusion_matrix(test.selected_modulation, winner_pred, labels=CLASS_NAMES)
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(MATRIX_OUT)
    print('Confusion matrix (rows=actual, columns=predicted):')
    print(pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
    selected_test = score_predictions(test, winner_pred)
    print(f'Unsafe predictions: {selected_test["unsafe_count"]} / {len(test)} ({selected_test["unsafe_rate"] * 100:.2f}%)')

    # Train deployable model on all available labelled simulation data only
    # AFTER model selection and unbiased held-out evaluation.
    final_model = clone(models[winner_name])
    final_model.fit(labels[FEATURES], labels.selected_modulation)
    package = {
        'model': final_model,
        'model_name': winner_name,
        'features': FEATURES,
        'ber_threshold': BER_LIMIT,
        'modulations': MODULATIONS,
        'minimum_snr_db': float(labels.estimated_snr_db.min()),
        'maximum_snr_db': float(labels.estimated_snr_db.max()),
        'minimum_noise_power': float(labels.estimated_noise_power.min()),
        'maximum_noise_power': float(labels.estimated_noise_power.max()),
        'training_records': 50000,
        'labelled_samples': len(labels),
        'heldout_test_accuracy': selected_test['accuracy'],
        'heldout_test_unsafe_count': selected_test['unsafe_count'],
        'heldout_test_size': len(test),
        'note': 'AWGN simulation only. No guarantee of real-world reliability or error-free file transfer.'
    }
    joblib.dump(package, MODEL_OUT)
    print('\n===== FILES SAVED =====')
    for p in [LABELS_OUT, COMPARISON_OUT, PREDICTIONS_OUT, MATRIX_OUT, MODEL_OUT]:
        print(p)
    print(f'Finished in {time.time() - started:.1f} seconds')
    print('IMPORTANT: Zero unsafe predictions on a test set would not prove zero risk on new channels.')


if __name__ == '__main__':
    main()
