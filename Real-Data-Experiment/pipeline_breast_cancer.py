import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import json
from datetime import datetime
import os
from imblearn.over_sampling import SMOTE

FRACTIONS = [0.1, 0.3, 0.5, 0.7, 0.9]
IE_COLS = [f"IE_{int(f*100)}p" for f in FRACTIONS]

def compute_ie(row):
    """Compute IE (Information Efficiency) with improved NaN handling"""
    try:
        # Get parameters from either validation or test set
        if "n_class_1_in_val" in row and "val_set_size" in row:
            α, β, p, r = row["n_class_1_in_val"], row["val_set_size"], row["precision"], row["recall"]
        elif "n_class_1_in_test" in row and "test_set_size" in row:
            α, β, p, r = row["n_class_1_in_test"], row["test_set_size"], row["precision"], row["recall"]
        else:
            return pd.Series({f"IE_{int(f*100)}p": float('nan') for f in FRACTIONS})
        
        # Check for invalid inputs
        if any(pd.isna(x) for x in (α, β, p, r)) or any(x <= 0 for x in (α, β)):
            return pd.Series({f"IE_{int(f*100)}p": float('nan') for f in FRACTIONS})
        
        # Handle zero precision/recall
        if p <= 0 or r <= 0:
            if p <= 0 and r <= 0:
                return pd.Series({f"IE_{int(f*100)}p": 0.0 for f in FRACTIONS})
            else:
                return pd.Series({f"IE_{int(f*100)}p": float('nan') for f in FRACTIONS})
        
        threshold = α * r / p
        out = {}
        
        for f in FRACTIONS:
            n = f * β
            # Skip if n is invalid
            if n <= 0:
                out[f"IE_{int(f*100)}p"] = float('nan')
                continue
                
            m = min(n, threshold)
            
            # Calculate T_model
            if β - m > 0:
                T_model = m * p + (n - m) * (α - m * p) / (β - m)
            else:
                T_model = m * p
            
            # Calculate T_rand with proper checks
            T_rand = n * (α / β)
            
            # Compute IE with proper NaN handling
            if pd.notna(T_rand) and T_rand > 0 and pd.notna(T_model):
                out[f"IE_{int(f*100)}p"] = T_model / T_rand
            else:
                out[f"IE_{int(f*100)}p"] = float('nan')
        
        return pd.Series(out)
    except Exception as e:
        print(f"Error in compute_ie: {e}")
        return pd.Series({f"IE_{int(f*100)}p": float('nan') for f in FRACTIONS})

# === NEW PERTURBATION FUNCTIONS ===
def _numeric_perturb(x, sigma, rng):
    return x + rng.normal(0.0, sigma)

def _nominal_perturb(x, categories, xi, rng):
    if rng.random() >= xi or pd.isna(x):
        return x
    cats = [c for c in categories if c != x]
    if not cats:
        return x
    return rng.choice(cats)

def _ordinal_perturb(x, order, xi, lam, rng):
    if rng.random() >= xi or pd.isna(x):
        return x
    if x not in order:
        return x
    idx_x = order.index(x)
    candidates, scores = [], []
    for v in order:
        if v == x:
            continue
        d = abs(order.index(v) - idx_x)
        candidates.append(v)
        scores.append(np.exp(-lam * d))
    probs = np.array(scores, dtype=float)
    probs /= probs.sum()
    return rng.choice(candidates, p=probs)

def perturb_dataset(dataset, features, kinds, params, m, random_state=42):
    rng = np.random.default_rng(random_state)
    out = []

    # Precompute categorical supports if not provided
    inferred_categories = {}
    for f, kind in zip(features, kinds):
        if kind == "nominal":
            cats = params.get(f, {}).get("categories")
            if cats is None:
                inferred_categories[f] = list(pd.unique(dataset[f].dropna()))
        elif kind == "ordinal":
            ord_list = params.get(f, {}).get("order")
            if ord_list is None:
                raise ValueError(f"Ordinal feature '{f}' requires an explicit 'order' list in params.")

    while len(out) < m:
        for _, row in dataset.iterrows():
            new_row = row.copy()

            for f, kind in zip(features, kinds):
                cfg = params.get(f, {})
                try:
                    if kind == "numerical":
                        sigma = float(cfg["sigma"])
                        new_row[f] = _numeric_perturb(new_row[f], sigma, rng)
                    elif kind == "nominal":
                        xi = float(cfg["xi"])
                        cats = cfg.get("categories") or inferred_categories.get(f) or list(pd.unique(dataset[f].dropna()))
                        new_row[f] = _nominal_perturb(new_row[f], cats, xi, rng)
                    elif kind == "ordinal":
                        xi = float(cfg["xi"])
                        lam = float(cfg["lambda"])
                        order = cfg["order"]
                        new_row[f] = _ordinal_perturb(new_row[f], order, xi, lam, rng)
                    else:
                        raise ValueError(f"Unknown kind '{kind}' for feature '{f}'.")
                except Exception as e:
                    print(f"[warn] feature '{f}' ({kind}) error: {e}")

            out.append(new_row)
            if len(out) >= m:
                break

    return pd.DataFrame(out).reset_index(drop=True)

def generate_multiple_noisy_datasets_improved(dataset, features, feature_kinds, perturbation_params, m, n_test_datasets, random_state_base=42):
    noisy_datasets = []
    for i in range(n_test_datasets):
        random_state = random_state_base + i if random_state_base is not None else None
        noisy_dataset = perturb_dataset(
            dataset=dataset,
            features=features,
            kinds=feature_kinds,
            params=perturbation_params,
            m=m,
            random_state=random_state
        )
        noisy_datasets.append(noisy_dataset)
    return noisy_datasets

def infer_feature_kinds(data, features):
    kinds = []
    for feature in features:
        col = data[feature]
        
        if set(col.unique()).issubset({0, 1, True, False}):
            kinds.append("nominal")
        elif np.issubdtype(col.dtype, np.integer):
            kinds.append("ordinal")
        elif np.issubdtype(col.dtype, np.floating):
            kinds.append("numerical")
        elif col.dtype == 'object' or col.dtype == 'string':
            kinds.append("nominal")
        else:
            kinds.append("numerical")
    
    return kinds

def create_perturbation_params(features, kinds, noise_add_std=0.1, nominal_xi=0.3, ordinal_xi=0.2, ordinal_lambda=1.0, data=None):
    params = {}
    
    for feature, kind in zip(features, kinds):
        if kind == "numerical":
            params[feature] = {"sigma": noise_add_std}
        elif kind == "nominal":
            param = {"xi": nominal_xi}
            if data is not None:
                param["categories"] = list(pd.unique(data[feature].dropna()))
            params[feature] = param
        elif kind == "ordinal":
            param = {"xi": ordinal_xi, "lambda": ordinal_lambda}
            if data is not None:
                unique_vals = sorted(pd.unique(data[feature].dropna()))
                param["order"] = unique_vals
            params[feature] = param
    
    return params

def stratified_subsample(X, y, subsample_fraction=0.7, random_state=42):
    """Take a stratified subsample of the data
    
    Args:
        X: feature matrix
        y: target vector
        subsample_fraction: fraction of data to sample (default 0.7)
        random_state: random state for reproducibility
    
    Returns:
        X_sub, y_sub: subsampled feature matrix and target vector
    """
    
    if not isinstance(random_state, np.random.RandomState):
        random_state = np.random.RandomState(random_state)
    
    # Get indices for each class
    unique_classes = np.unique(y)
    class_indices = {c: np.where(y == c)[0] for c in unique_classes}
    
    # Calculate number of samples needed for each class
    class_counts = {c: len(indices) for c, indices in class_indices.items()}
    class_samples = {c: int(np.ceil(count * subsample_fraction)) 
                    for c, count in class_counts.items()}
    
    # Sample indices for each class
    sampled_indices = []
    for c in unique_classes:
        n_samples = class_samples[c]
        if n_samples > 0:
            sampled_indices.extend(
                random_state.choice(class_indices[c], size=n_samples, replace=False)
            )
    
    # Sort indices to preserve original order
    sampled_indices = np.sort(sampled_indices)
    
    return X[sampled_indices], y[sampled_indices], sampled_indices

def safe_smote_balance(X_train, y_train, random_state=42):
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)
    if not isinstance(y_train, pd.Series):
        y_train = pd.Series(y_train)
    
    y_train_counts = y_train.value_counts()
    classes = y_train_counts.index.tolist()
    if len(classes) < 2:
        return X_train.copy(), y_train.copy()
    
    minority_class = y_train_counts.idxmin()
    n_minority = y_train_counts[minority_class]
    majority_class = y_train_counts.idxmax()
    majority_count = y_train_counts[majority_class]
    
    if n_minority == 0:
        return X_train.copy(), y_train.copy()
    elif n_minority == 1:
        minority_indices = np.where(y_train == minority_class)[0]
        X_minority = X_train.iloc[minority_indices]
        y_minority = y_train.iloc[minority_indices]
        n_duplicates = majority_count - 1
        X_dup = pd.concat([X_minority] * n_duplicates, ignore_index=True)
        y_dup = pd.concat([y_minority] * n_duplicates, ignore_index=True)
        X_train_balanced = pd.concat([X_train, X_dup], ignore_index=True)
        y_train_balanced = pd.concat([y_train, y_dup], ignore_index=True)
        return X_train_balanced.values, y_train_balanced.values
    elif n_minority >= 2:
        try:
            smote_k = min(5, n_minority - 1)
            sm = SMOTE(k_neighbors=smote_k, random_state=random_state)
            X_train_balanced, y_train_balanced = sm.fit_resample(X_train, y_train)
            return X_train_balanced, y_train_balanced
        except Exception as e:
            print(f"SMOTE failed, using simple duplication: {e}")
            minority_indices = np.where(y_train == minority_class)[0]
            X_minority = X_train.iloc[minority_indices]
            y_minority = y_train.iloc[minority_indices]
            n_duplicates = majority_count - n_minority
            X_dup = pd.concat([X_minority] * n_duplicates, ignore_index=True)
            y_dup = pd.concat([y_minority] * n_duplicates, ignore_index=True)
            X_train_balanced = pd.concat([X_train, X_dup], ignore_index=True)
            y_train_balanced = pd.concat([y_train, y_dup], ignore_index=True)
            return X_train_balanced.values, y_train_balanced.values
    else:
        return X_train.copy(), y_train.copy()

def load_data():
    """Load and prepare the breast cancer dataset"""
    data = pd.read_csv('breast_cancer_processed.csv')
    feature_columns = [col for col in data.columns if col not in ['diagnosis_binary', 'id', 'diagnosis', 'diagnosis_description']]
    X = data[feature_columns].values
    y = data['diagnosis_binary'].values
    return X, y, feature_columns

def create_5x100_splits(X, y, data, random_state=42):
    """Return 5 disjoint pieces of exactly 100 samples each, stratified.
    Returns a list of dictionaries, each containing:
    - piece_idx: 1-based index of the piece
    - X: feature matrix (~100 samples)
    - y: target vector (~100 samples)
    - data: pandas DataFrame containing both features and target
    - indices: original indices of samples in this piece
    
    Note: Uses test_idx from StratifiedKFold to get ~100 samples per piece
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    pieces = []
    
    for piece_idx, (_, test_idx) in enumerate(skf.split(X, y), 1):
        pieces.append({
            'piece_idx': piece_idx,
            'X': X[test_idx],  # ~100 samples from test_idx
            'y': y[test_idx],
            'data': data.iloc[test_idx].reset_index(drop=True),
            'indices': test_idx
        })
        
    return pieces

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance on test set"""
    y_pred = model.predict(X_test)
    
    # Debug: Check if only one class is predicted
    unique_preds = np.unique(y_pred)
    if len(unique_preds) == 1:
        print(f"Warning: Model predicted only class {unique_preds[0]}")
        print(f"True labels distribution: {np.unique(y_test, return_counts=True)}")
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    
    # Fix: Use labels=[0,1] and check cm.size instead of len(cm)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm.tolist(),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp)
    }

def train_decision_tree(X_train, y_train, params):
    """Train a decision tree with given parameters"""
    model = DecisionTreeClassifier(
        max_depth=params['max_depth'],
        min_samples_split=params['min_samples_split'],
        min_samples_leaf=params['min_samples_leaf'],
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

def process_fold_with_perturbation(X_train_fold, y_train_fold, X_val_fold, y_val_fold, 
                                 data_train_fold, data_val_fold, feature_names, 
                                 perturbation_params, piece_idx, fold_idx, target_column=None):
    """Helper function to process a single fold with perturbation approach"""
    
    print(f"\n--- Step 3: Running 100 iterations for Piece {piece_idx}, Fold {fold_idx + 1} ---")
    
    fold_results = []
    best_models = []
    
    for iteration in range(100):
        if iteration % 20 == 0:
            print(f"  Iteration {iteration + 1}/100")
        
        # Generate perturbed validation data
        perturbed_data_val = generate_multiple_noisy_datasets_improved(
            dataset=data_val_fold[feature_names],
            features=feature_names,
            feature_kinds=infer_feature_kinds(data_val_fold, feature_names),
            perturbation_params=perturbation_params,
            m=len(data_val_fold),
            n_test_datasets=1,
            random_state_base=iteration
        )[0] # Take the first perturbed dataset
        
        # Train model on original training data
        model_params = {
            'max_depth': np.random.randint(3, 15),
            'min_samples_split': np.random.randint(2, 20),
            'min_samples_leaf': np.random.randint(1, 10)
        }
        
        model = train_decision_tree(X_train_fold, y_train_fold, model_params)
        
        # Evaluate on original validation data
        orig_eval = evaluate_model(model, X_val_fold, y_val_fold)
        
        # Evaluate on perturbed validation data
        if target_column:
            # For cervical cancer, use the specific target column
            X_val_perturbed = perturbed_data_val[feature_names].values
            y_val_perturbed = perturbed_data_val[f'{target_column}_binary'].values
        else:
            # For heart disease, use heart_disease target
            X_val_perturbed = perturbed_data_val[feature_names].values
            y_val_perturbed = perturbed_data_val['heart_disease'].values
        
        perturbed_eval = evaluate_model(model, X_val_perturbed, y_val_perturbed)
        
        # Store results
        result = {
            'piece': piece_idx,
            'fold': fold_idx + 1,
            'iteration': iteration + 1,
            'method': 'new',
            'evaluation_type': 'validation',
            'f1_score': orig_eval['f1_score'],
            'precision': orig_eval['precision'],
            'recall': orig_eval['recall'],
            'accuracy': orig_eval['accuracy'],
            'perturbed_f1_score': perturbed_eval['f1_score'],
            'perturbed_precision': perturbed_eval['precision'],
            'perturbed_recall': perturbed_eval['recall'],
            'perturbed_accuracy': perturbed_eval['accuracy'],
            'model_params': model_params,
            'n_class_1_in_val': np.sum(y_val_fold == 1),
            'val_set_size': len(y_val_fold)
        }
        
        fold_results.append(result)
        best_models.append((orig_eval['f1_score'], model, model_params, result))
    
    # Select top 12 models for this fold
    best_models.sort(key=lambda x: x[0], reverse=True)
    top_12_models = best_models[:12]
    
    print(f"  Fold {fold_idx + 1} complete: {len(fold_results)} iterations, {len(top_12_models)} top models selected")
    
    return fold_results, top_12_models

def evaluate_final_test_set(all_models_across_folds, X_test_final, y_test_final, piece_idx, target_column=None):
    """Helper function to evaluate models on final test set"""
    
    if len(X_test_final) == 0:
        return []
    
    print(f"\n--- Step 4: Final evaluation on test set for Piece {piece_idx} ---")
    
    final_test_results = []
    for i, (f1_score, model, model_params, orig_result) in enumerate(all_models_across_folds):
        test_eval = evaluate_model(model, X_test_final, y_test_final)
        
        final_result = {
            'piece': piece_idx,
            'fold': 'final',
            'iteration': i + 1,
            'method': 'new',
            'evaluation_type': 'test',
            'f1_score': test_eval['f1_score'],
            'precision': test_eval['precision'],
            'recall': test_eval['recall'],
            'accuracy': test_eval['accuracy'],
            'model_params': model_params,
            'n_class_1_in_test': np.sum(y_test_final == 1),
            'test_set_size': len(y_test_final)
        }
        
        final_test_results.append(final_result)
    
    print(f"  Final test evaluation complete: {len(final_test_results)} models evaluated")
    return final_test_results

def main_integrated_pipeline(noise_add_std=0.1, nominal_xi=0.3, ordinal_xi=0.2, ordinal_lambda=1.0):
    """Main integrated pipeline with the new perturbation approach
    
    This version evaluates all metrics (F1 and all IE values) in parallel, selecting the best models
    for each metric type. This allows direct comparison between metrics and between the naive and
    PVF approaches.
    
    Args:
        noise_add_std: Standard deviation for numerical feature perturbation
        nominal_xi: Probability of perturbing nominal features
        ordinal_xi: Probability of perturbing ordinal features
        ordinal_lambda: Lambda parameter for ordinal perturbation
    """
    """Main integrated pipeline with the new perturbation approach"""
    print(f"=== Integrated Final Pipeline: 5 Data Pieces, Each with 100 samples ===")
    print(f"=== For each piece: 1 piece (100) for train/val, other 4 pieces (400) for test ===")
    print(f"=== Using NEW PERTURBATION APPROACH ===")
    print(f"=== Numerical Sigma: {noise_add_std} ===")
    print(f"=== Nominal Xi: {nominal_xi} ===")
    print(f"=== Ordinal Xi: {ordinal_xi}, Lambda: {ordinal_lambda} ===")
    print("Expected output: 252,500 validation results (5 pieces × 5 folds × 100 iterations × 101 results per iteration)")
    
    X, y, feature_names = load_data()
    data = pd.read_csv('breast_cancer_processed.csv')
    
    # Pre-Step: Split the original data into 5 pieces of 100 samples each, stratified by y
    print("=== Pre-Step: Creating 5 Disjoint Pieces of 100 Samples Each ===")
    data_pieces = create_5x100_splits(X, y, data)
    
    for piece in data_pieces:
        piece_idx = piece['piece_idx']
        y_piece = piece['y']
        print(f"Piece {piece_idx}: {len(y_piece)} samples, class distribution: {np.bincount(y_piece)}")
    
    # Create external test sets (union of other 4 pieces for each piece)
    external_test_sets = []
    for i, current_piece in enumerate(data_pieces):
        # Combine other 4 pieces for testing
        other_pieces_indices = []
        for j, other_piece in enumerate(data_pieces):
            if j != i:  # Skip current piece
                other_pieces_indices.extend(other_piece['indices'])
        
        external_test_sets.append({
            'piece_idx': current_piece['piece_idx'],
            'X_test': X[other_pieces_indices],
            'y_test': y[other_pieces_indices],
            'data_test': data.iloc[other_pieces_indices].reset_index(drop=True)
        })
        print(f"External test set for Piece {current_piece['piece_idx']}: "
              f"{len(other_pieces_indices)} samples, "
              f"class distribution: {np.bincount(y[other_pieces_indices])}")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"breast_cancer_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Store overall results
    all_pieces_results = []
    
    # Run the complete pipeline for each data piece
    for piece_idx, piece_data in enumerate(data_pieces, 1):
        print(f"\n{'='*80}")
        print(f"=== PROCESSING DATA PIECE {piece_idx}/5 ===")
        print(f"{'='*80}")
        
        X_piece, y_piece, data_piece = piece_data['X'], piece_data['y'], piece_data['data']
        
        # Split the piece (already 100 samples) into 5 folds using StratifiedKFold
        print(f"\n--- Creating 5 stratified folds for Piece {piece_idx} ---")
        print(f"Piece size: {len(X_piece)} samples, class distribution: {np.bincount(y_piece)}")
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        all_indices = list(skf.split(X_piece, y_piece))
        
        piece_output_dir = f"{output_dir}/piece_{piece_idx}"
        os.makedirs(piece_output_dir, exist_ok=True)
        
        all_validation_results = []
        all_models_across_folds = []
        
        # Run cross-validation for each fold
        for fold_idx in range(5):
            print(f"\n=== Processing Piece {piece_idx}, Fold {fold_idx + 1}/5 ===")
            
            train_indices = all_indices[fold_idx][0]
            val_indices = all_indices[fold_idx][1]
            
            X_train_fold = X_piece[train_indices]
            y_train_fold = y_piece[train_indices]
            data_train_fold = data_piece.iloc[train_indices].reset_index(drop=True)
            
            X_val_fold = X_piece[val_indices]
            y_val_fold = y_piece[val_indices]
            data_val_fold = data_piece.iloc[val_indices].reset_index(drop=True)
            
            print(f"Piece {piece_idx}, Fold {fold_idx + 1}: "
                  f"Train size: {X_train_fold.shape[0]}, "
                  f"Train class distribution: {np.bincount(y_train_fold)}, "
                  f"Validation size: {X_val_fold.shape[0]}, "
                  f"Validation class distribution: {np.bincount(y_val_fold)}")
            
            # === NEW: Infer feature kinds and create perturbation parameters ===
            # Infer from whole piece to get stable categories
            feature_kinds = infer_feature_kinds(data_piece, feature_names)
            perturbation_params = create_perturbation_params(
                features=feature_names,
                kinds=feature_kinds,
                noise_add_std=noise_add_std,
                nominal_xi=nominal_xi,
                ordinal_xi=ordinal_xi,
                ordinal_lambda=ordinal_lambda,
                data=data_piece  # Use whole piece data for stable categories
            )
            
            print(f"Feature kinds: {dict(zip(feature_names, feature_kinds))}")
            
            # Step 3: Take stratified 70% subsample of training fold 100 times
            all_results = []
            all_models = []
            
            for iteration in range(100):
                seed = 42 + 1000*piece_idx + 100*fold_idx + iteration
                print(f"  Piece {piece_idx}, Fold {fold_idx + 1}, Iteration {iteration+1}/100")
                
                # Take stratified subsample
                X_train_sample, y_train_sample, sample_indices = stratified_subsample(
                    X_train_fold, y_train_fold, 
                    subsample_fraction=0.7, 
                    random_state=seed
                )
                data_train_sample = data_train_fold.iloc[sample_indices].reset_index(drop=True)
                
                # Scale and train model
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train_sample)
                
                # Balance the scaled data
                X_res, y_res = safe_smote_balance(X_train_scaled, y_train_sample, random_state=iteration)
                
                # Train model with fixed hyperparameters
                params = {'max_depth': 4, 'min_samples_split': 2, 'min_samples_leaf': 1}
                model = train_decision_tree(X_res, y_res, params)
                
                # Store model info including the scaler
                model_info = {
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'iteration': iteration + 1,
                    'model': model,
                    'scaler': scaler,  # Store the scaler with the model
                    'feature_names': feature_names,
                    'training_params': params,
                    'random_state': iteration,
                    'subsample_indices': sample_indices  # Store which samples were used
                }
                all_models.append(model_info)
                
                # Get feature information
                feature_importance = model.feature_importances_
                used_features_mask = feature_importance > 0
                n_features_used = int(np.sum(used_features_mask))
                used_feature_names = [feature_names[j] for j in range(len(feature_names)) if used_features_mask[j]]
                feature_names_str = ';'.join(used_feature_names)
                
                # Step 4: Validate using both old and new approaches
                # Old Method: Test once on clean validation fold
                X_val_scaled = scaler.transform(X_val_fold)
                val_metrics_old = evaluate_model(model, X_val_scaled, y_val_fold)
                n_class_1_in_val = int(np.sum(y_val_fold == 1))
                val_set_size = len(y_val_fold)
                
                old_test_row = {
                    'n_class_1_in_val': n_class_1_in_val,
                    'val_set_size': val_set_size,
                    'precision': val_metrics_old['precision'],
                    'recall': val_metrics_old['recall']
                }
                old_ie_results = compute_ie(pd.Series(old_test_row))
                
                if iteration == 0:
                    print(f"    Old IE Debug - precision: {val_metrics_old['precision']:.4f}, recall: {val_metrics_old['recall']:.4f}")
                
                all_results.append({
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'iteration': iteration + 1,
                    'feature_names': feature_names_str,
                    'n_features_used': n_features_used,
                    'method': 'old',
                    'f1_score': val_metrics_old['f1_score'],
                    'accuracy': val_metrics_old['accuracy'],
                    'precision': val_metrics_old['precision'],
                    'recall': val_metrics_old['recall'],
                    'n_class_1_in_val': n_class_1_in_val,
                    'val_set_size': val_set_size,
                    'IE_10p': old_ie_results.get('IE_10p', float('nan')),
                    'IE_30p': old_ie_results.get('IE_30p', float('nan')),
                    'IE_50p': old_ie_results.get('IE_50p', float('nan')),
                    'IE_70p': old_ie_results.get('IE_70p', float('nan')),
                    'IE_90p': old_ie_results.get('IE_90p', float('nan'))
                })
                
                # === NEW METHOD: Use improved perturbation approach ===
                m = len(data_val_fold)
                n_test_datasets = 100
                
                # Generate noisy datasets using the new approach
                noisy_datasets = generate_multiple_noisy_datasets_improved(
                    dataset=data_val_fold[feature_names],
                    features=feature_names,
                    feature_kinds=feature_kinds,
                    perturbation_params=perturbation_params,
                    m=m,
                    n_test_datasets=n_test_datasets,
                    random_state_base=iteration
                )
                
                # Test on each noisy dataset
                for noisy_idx, noisy_df in enumerate(noisy_datasets):
                    X_noisy = noisy_df[feature_names].values
                    X_noisy_scaled = scaler.transform(X_noisy)
                    y_noisy = data_val_fold['diagnosis_binary'].values
                    noisy_metrics = evaluate_model(model, X_noisy_scaled, y_noisy)
                    
                    noisy_test_row = {
                        'n_class_1_in_val': n_class_1_in_val,
                        'val_set_size': val_set_size,
                        'precision': noisy_metrics['precision'],
                        'recall': noisy_metrics['recall']
                    }
                    noisy_ie = compute_ie(pd.Series(noisy_test_row))
                    
                    if iteration == 0 and noisy_idx == 0:
                        print(f"    New IE Debug - precision: {noisy_metrics['precision']:.4f}, recall: {noisy_metrics['recall']:.4f}")
                    
                    all_results.append({
                        'piece': piece_idx,
                        'fold': fold_idx + 1,
                        'iteration': iteration + 1,
                        'noisy_dataset_idx': noisy_idx + 1,
                        'feature_names': feature_names_str,
                        'n_features_used': n_features_used,
                        'method': 'new',
                        'f1_score': noisy_metrics['f1_score'],
                        'accuracy': noisy_metrics['accuracy'],
                        'precision': noisy_metrics['precision'],
                        'recall': noisy_metrics['recall'],
                        'n_class_1_in_val': n_class_1_in_val,
                        'val_set_size': val_set_size,
                        'IE_10p': noisy_ie.get('IE_10p', float('nan')),
                        'IE_30p': noisy_ie.get('IE_30p', float('nan')),
                        'IE_50p': noisy_ie.get('IE_50p', float('nan')),
                        'IE_70p': noisy_ie.get('IE_70p', float('nan')),
                        'IE_90p': noisy_ie.get('IE_90p', float('nan'))
                    })
            
            # Store results for this fold
            fold_results_df = pd.DataFrame(all_results)
            all_validation_results.append(fold_results_df)
            all_models_across_folds.extend(all_models)
            
            # Save results for this fold
            fold_dir = f"{piece_output_dir}/fold_{fold_idx + 1}"
            os.makedirs(fold_dir, exist_ok=True)
            
            all_results_path = f"{fold_dir}/all_validation_results.csv"
            fold_results_df.to_csv(all_results_path, index=False)
            print(f"  Saved validation results to {all_results_path}")
            print(f"  Validation results: {len(fold_results_df)} rows (expected: 10,100 = 100 iterations × 101 results per iteration)")
            
            # Step 5: Select 12 best models for THIS FOLD
            print(f"\n--- Step 5: Selecting 12 Best Models for Piece {piece_idx}, Fold {fold_idx + 1} ---")
            
            # The IE values are already calculated and stored in fold_results_df
            fold_results_df_with_ie = fold_results_df.copy()
            
            # Select 12 best models for this fold
            selected_models_for_fold = []
            
            # Old method selections
            old_df = fold_results_df_with_ie[fold_results_df_with_ie['method'] == 'old'].copy()
            new_df = fold_results_df_with_ie[fold_results_df_with_ie['method'] == 'new'].copy()
            
            # Debug: Check what IE values are actually in the DataFrame
            print(f"  Debug - Old method DataFrame columns: {old_df.columns.tolist()}")
            print(f"  Debug - Old method IE_10p sample values: {old_df['IE_10p'].head(3).values.tolist()}")
            print(f"  Debug - Old method IE_10p non-NaN count: {old_df['IE_10p'].notna().sum()}")
            print(f"  Debug - New method IE_10p non-NaN count: {new_df['IE_10p'].notna().sum()}")
            
            # Select best models for each metric (F1 and all IE values)
            print("\n=== Selecting Best Models for Each Metric ===")
            
            # 1. F1 Score Selection
            print("\n--- F1 Score Models ---")
            
            # 1a. Old method - Best F1 score on clean validation
            if not old_df.empty:
                best_old_f1 = old_df.loc[old_df['f1_score'].idxmax()]
                selected_models_for_fold.append({
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'category': 'old_best_f1',
                    'iteration': best_old_f1['iteration'],
                    'method': 'old',
                    'evaluation_type': 'f1',
                    'feature_names': best_old_f1['feature_names'],
                    'f1_score': best_old_f1['f1_score'],
                    'precision': best_old_f1['precision'],
                    'recall': best_old_f1['recall'],
                    'ie_values': {col: best_old_f1.get(col, 'N/A') for col in IE_COLS},
                    'n_class_1_in_val': best_old_f1['n_class_1_in_val'],
                    'val_set_size': best_old_f1['val_set_size']
                })
                print(f"  Old method - Best F1: {best_old_f1['f1_score']:.4f} (Iteration {best_old_f1['iteration']})")
            
            # 1b. New method (PVF) - Best F1 score (25th percentile)
            if not new_df.empty:
                # Calculate 25th percentile F1 for each iteration
                new_25p_results = []
                for iteration in new_df['iteration'].unique():
                    iteration_data = new_df[new_df['iteration'] == iteration]
                    f1_25p = np.percentile(iteration_data['f1_score'], 25)
                    first_row = iteration_data.iloc[0]
                    new_25p_results.append({
                        'iteration': iteration,
                        'f1_score': f1_25p,
                        'feature_names': first_row['feature_names'],
                        'precision': np.percentile(iteration_data['precision'], 25),
                        'recall': np.percentile(iteration_data['recall'], 25),
                        'n_class_1_in_val': first_row['n_class_1_in_val'],
                        'val_set_size': first_row['val_set_size'],
                        **{col: np.percentile(iteration_data[col].dropna(), 25) for col in IE_COLS}
                    })
                
                # Find best iteration by 25th percentile F1
                new_25p_df = pd.DataFrame(new_25p_results)
                best_new_f1 = new_25p_df.loc[new_25p_df['f1_score'].idxmax()]
                selected_models_for_fold.append({
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'category': 'new_best_f1_25p',
                    'iteration': best_new_f1['iteration'],
                    'method': 'new',
                    'evaluation_type': 'f1_25p',
                    'feature_names': best_new_f1['feature_names'],
                    'f1_score': best_new_f1['f1_score'],
                    'precision': best_new_f1['precision'],
                    'recall': best_new_f1['recall'],
                    'ie_values': {col: best_new_f1.get(col, 'N/A') for col in IE_COLS},
                    'n_class_1_in_val': best_new_f1['n_class_1_in_val'],
                    'val_set_size': best_new_f1['val_set_size']
                })
                print(f"  New method - Best F1 25p: {best_new_f1['f1_score']:.4f} (Iteration {best_new_f1['iteration']})")
            
            # 2. IE Score Selection for each gamma
            print("\n--- IE Score Models ---")
            
            for ie_col in IE_COLS:
                print(f"\n  {ie_col} Models:")
                
                # 2a. Old method - Best IE score on clean validation
                if not old_df.empty and ie_col in old_df.columns:
                    non_na_count = old_df[ie_col].notna().sum()
                    if non_na_count > 0:
                        best_old_ie = old_df.loc[old_df[ie_col].idxmax()]
                        selected_models_for_fold.append({
                            'piece': piece_idx,
                            'fold': fold_idx + 1,
                            'category': f'old_best_{ie_col}',
                            'iteration': best_old_ie['iteration'],
                            'method': 'old',
                            'evaluation_type': ie_col,
                            'feature_names': best_old_ie['feature_names'],
                            'f1_score': best_old_ie['f1_score'],
                            'precision': best_old_ie['precision'],
                            'recall': best_old_ie['recall'],
                            'ie_values': {col: best_old_ie.get(col, 'N/A') for col in IE_COLS},
                            'n_class_1_in_val': best_old_ie['n_class_1_in_val'],
                            'val_set_size': best_old_ie['val_set_size']
                        })
                        print(f"    Old method - Best {ie_col}: {best_old_ie[ie_col]:.4f} (Iteration {best_old_ie['iteration']})")
                
                # 2b. New method (PVF) - Best IE score (25th percentile)
                if not new_df.empty:
                    # Calculate 25th percentile IE for each iteration
                    new_25p_results = []
                    for iteration in new_df['iteration'].unique():
                        iteration_data = new_df[new_df['iteration'] == iteration]
                        ie_values = iteration_data[ie_col].dropna()
                        if len(ie_values) > 0:
                            ie_25p = np.percentile(ie_values, 25)
                            first_row = iteration_data.iloc[0]
                            new_25p_results.append({
                                'iteration': iteration,
                                ie_col: ie_25p,
                                'feature_names': first_row['feature_names'],
                                'f1_score': np.percentile(iteration_data['f1_score'], 25),
                                'precision': np.percentile(iteration_data['precision'], 25),
                                'recall': np.percentile(iteration_data['recall'], 25),
                                'n_class_1_in_val': first_row['n_class_1_in_val'],
                                'val_set_size': first_row['val_set_size'],
                                **{col: np.percentile(iteration_data[col].dropna(), 25) for col in IE_COLS}
                            })
                    
                    if new_25p_results:
                        # Find best iteration by 25th percentile IE
                        new_25p_df = pd.DataFrame(new_25p_results)
                        best_new_ie = new_25p_df.loc[new_25p_df[ie_col].idxmax()]
                        selected_models_for_fold.append({
                            'piece': piece_idx,
                            'fold': fold_idx + 1,
                            'category': f'new_best_{ie_col}_25p',
                            'iteration': best_new_ie['iteration'],
                            'method': 'new',
                            'evaluation_type': f'{ie_col}_25p',
                            'feature_names': best_new_ie['feature_names'],
                            'f1_score': best_new_ie['f1_score'],
                            'precision': best_new_ie['precision'],
                            'recall': best_new_ie['recall'],
                            'ie_values': {col: best_new_ie.get(col, 'N/A') for col in IE_COLS},
                            'n_class_1_in_val': best_new_ie['n_class_1_in_val'],
                            'val_set_size': best_new_ie['val_set_size']
                        })
                        print(f"    New method - Best {ie_col} 25p: {best_new_ie[ie_col]:.4f} (Iteration {best_new_ie['iteration']})")
                        print(f"  New method - Best {ie_col} 25p: {best_new_ie[ie_col]:.4f} (Iteration {best_new_ie['iteration']})")
            
            print(f"\nSelected {len(selected_models_for_fold)} models for Piece {piece_idx}, Fold {fold_idx + 1}")
            
            # Step 6: Test these 12 models on the external test set (other 4 pieces)
            print(f"\n--- Step 6: Testing Selected Models on External Test Set for Piece {piece_idx}, Fold {fold_idx + 1} ---")
            
            # Get the external test set for this piece
            external_test = next(test_set for test_set in external_test_sets 
                               if test_set['piece_idx'] == piece_idx)
            
            X_test_external = external_test['X_test']
            y_test_external = external_test['y_test']
            
            final_test_results_for_fold = []
            n_class_1_in_test = int(np.sum(y_test_external == 1))
            test_set_size = len(y_test_external)
            
            print(f"External test set size: {test_set_size}, "
                  f"class distribution: {np.bincount(y_test_external)}")
            
            # Create a dictionary to store results by evaluation type for organizing
            results_by_evaluation_type = {}
            
            for i, model_info in enumerate(selected_models_for_fold):
                print(f"  Testing model {i+1}/12: {model_info['category']}")
                
                # Find the corresponding model and scaler
                model_found = False
                for stored_model in all_models:
                    if (stored_model['fold'] == model_info['fold'] and 
                        stored_model['iteration'] == model_info['iteration']):
                        trained_model = stored_model['model']
                        trained_scaler = stored_model['scaler']  # Get the correct scaler
                        model_found = True
                        break
                
                if not model_found:
                    print(f"    Warning: Model not found for fold {model_info['fold']}, "
                          f"iteration {model_info['iteration']}")
                    continue
                
                # Get feature information
                feature_importance = trained_model.feature_importances_
                used_features_mask = feature_importance > 0
                n_features_used = int(np.sum(used_features_mask))
                used_feature_names = [feature_names[j] for j in range(len(feature_names)) 
                                    if used_features_mask[j]]
                feature_names_str = ';'.join(used_feature_names)
                
                # Scale external test data using the model's own scaler
                X_test_scaled = trained_scaler.transform(X_test_external)
                test_metrics = evaluate_model(trained_model, X_test_scaled, y_test_external)
                    
                # Calculate IE values for the test results
                test_row = {
                    'n_class_1_in_test': n_class_1_in_test,
                    'test_set_size': test_set_size,
                    'precision': test_metrics['precision'],
                    'recall': test_metrics['recall']
                }
                ie_results = compute_ie(pd.Series(test_row))
                    
                # Debug: Print IE calculation inputs
                print(f"    IE Debug - n_class_1_in_test: {n_class_1_in_test}, test_set_size: {test_set_size}")
                print(f"    IE Debug - precision: {test_metrics['precision']:.4f}, recall: {test_metrics['recall']:.4f}")
                print(f"    IE Debug - IE results: {ie_results.to_dict()}")
                    
                # Helper function to safely get IE values
                def safe_get_ie(ie_results, key):
                    try:
                        return ie_results[key]
                    except (KeyError, IndexError):
                        return 'N/A'
                    
                # Create result entry
                result_entry = {
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'category': model_info['category'],
                    'iteration': model_info['iteration'],
                    'method': model_info['method'],
                    'evaluation_type': model_info['evaluation_type'],
                    'feature_names': feature_names_str,
                    'n_features_used': n_features_used,
                    'f1_score': test_metrics['f1_score'],
                    'accuracy': test_metrics['accuracy'],
                    'precision': test_metrics['precision'],
                    'recall': test_metrics['recall'],
                    'n_class_1_in_test': n_class_1_in_test,
                    'test_set_size': test_set_size,
                    'IE_10p': safe_get_ie(ie_results, 'IE_10p'),
                    'IE_30p': safe_get_ie(ie_results, 'IE_30p'),
                    'IE_50p': safe_get_ie(ie_results, 'IE_50p'),
                    'IE_70p': safe_get_ie(ie_results, 'IE_70p'),
                    'IE_90p': safe_get_ie(ie_results, 'IE_90p')
                }
                
                # Store result by evaluation type for organizing
                eval_type = model_info['evaluation_type']
                if eval_type not in results_by_evaluation_type:
                    results_by_evaluation_type[eval_type] = {'old': None, 'new': None}
                
                if model_info['method'] == 'old':
                    results_by_evaluation_type[eval_type]['old'] = result_entry
                else:
                    results_by_evaluation_type[eval_type]['new'] = result_entry
                
                final_test_results_for_fold.append(result_entry)
                
                print(f"    F1: {test_metrics['f1_score']:.4f}, Precision: {test_metrics['precision']:.4f}, Recall: {test_metrics['recall']:.4f}")
                
                # Reorganize results so that new and old approach rows for the same metric are next to each other
                organized_final_test_results_for_fold = []
                
                # Define the order of evaluation types (matching the actual types used in selection)
                evaluation_type_order = [
                    'f1', 'f1_25p',           # F1 score comparisons
                    'IE_10p', 'IE_10p_25p',   # IE_10p comparisons
                    'IE_30p', 'IE_30p_25p',   # IE_30p comparisons
                    'IE_50p', 'IE_50p_25p',   # IE_50p comparisons
                    'IE_70p', 'IE_70p_25p',   # IE_70p comparisons
                    'IE_90p', 'IE_90p_25p'    # IE_90p comparisons
                ]
                
                for eval_type in evaluation_type_order:
                    if eval_type in results_by_evaluation_type:
                        # Add old method result first (if exists)
                        if results_by_evaluation_type[eval_type]['old'] is not None:
                            organized_final_test_results_for_fold.append(results_by_evaluation_type[eval_type]['old'])
                        
                        # Add new method result second (if exists)
                        if results_by_evaluation_type[eval_type]['new'] is not None:
                            organized_final_test_results_for_fold.append(results_by_evaluation_type[eval_type]['new'])
            
            # Save final results for this fold
            if final_test_results_for_fold:
                # Group results by metric type
                results_by_metric = {
                    'f1': [],
                    'ie_10p': [],
                    'ie_30p': [],
                    'ie_50p': [],
                    'ie_70p': [],
                    'ie_90p': []
                }
                
                for result in final_test_results_for_fold:
                    eval_type = result['evaluation_type']
                    if eval_type == 'f1' or eval_type == 'f1_25p':
                        results_by_metric['f1'].append(result)
                    else:
                        # Remove '_25p' suffix and convert to lowercase
                        metric = eval_type.lower().replace('_25p', '')
                        if metric in results_by_metric:
                            results_by_metric[metric].append(result)
                
                # Save results for each metric type
                for metric, results in results_by_metric.items():
                    if results:
                        metric_df = pd.DataFrame(results)
                        metric_path = f"{fold_dir}/final_test_results_{metric}.csv"
                        metric_df.to_csv(metric_path, index=False)
                        print(f"Final test results for {metric.upper()} saved to: {metric_path}")
                
                # Save all results in chronological order
                final_test_df = pd.DataFrame(final_test_results_for_fold)
                final_test_path = f"{fold_dir}/final_test_results_all.csv"
                final_test_df.to_csv(final_test_path, index=False)
                print(f"All final test results saved to: {final_test_path}")
            
            # Save selected models summary for this fold
            selected_models_summary_for_fold = []
            for model_info in selected_models_for_fold:
                summary = {
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'category': model_info['category'],
                    'iteration': model_info['iteration'],
                    'method': model_info['method'],
                    'evaluation_type': model_info['evaluation_type'],
                    'feature_names': model_info['feature_names'],
                    'metrics': {
                        'f1_score': model_info['f1_score'],
                        'precision': model_info['precision'],
                        'recall': model_info['recall']
                    },
                    'ie_values': model_info['ie_values'],
                    'dataset_info': {
                        'n_class_1_in_val': model_info['n_class_1_in_val'],
                        'val_set_size': model_info['val_set_size']
                    }
                }
                selected_models_summary_for_fold.append(summary)
            
            selected_models_df = pd.DataFrame(selected_models_summary_for_fold)
            selected_models_path = f"{fold_dir}/selected_models_summary.csv"
            selected_models_df.to_csv(selected_models_path, index=False)
            print(f"Selected models summary for Piece {piece_idx}, Fold {fold_idx + 1} saved to: {selected_models_path}")
            
            # Store results for this fold
            all_pieces_results.append({
                'piece': piece_idx,
                'fold': fold_idx + 1,
                'selected_models': selected_models_for_fold,
                'final_test_results': final_test_results_for_fold if final_test_results_for_fold else [],
                'n_models': len(selected_models_for_fold)
            })
            
            # Save summary for this fold
            fold_summary = {
                'piece': piece_idx,
                'fold': fold_idx + 1,
                'experiment': f'integrated_final_pipeline',
                'timestamp': timestamp,
                'train_size': X_train_fold.shape[0],
                'val_size': X_val_fold.shape[0],
                'iterations': 100,
                'n_models': len(all_models),
                'selected_models': len(selected_models_for_fold)
            }
            
            with open(f"{fold_dir}/summary.json", 'w') as f:
                json.dump(fold_summary, f, indent=2, default=str)
            print(f"  Summary saved to {fold_dir}/summary.json")
    
    print(f"\n{'='*80}")
    print(f"=== INTEGRATED PIPELINE COMPLETE! ===")
    print(f"{'='*80}")
    print(f"All files saved to: {output_dir}/")
    print(f"Key differences from brute_force.py:")
    print(f"  ✓ Using improved perturb_dataset() instead of add_noise_to_features()")
    print(f"  ✓ Automatic feature kind inference")
    print(f"  ✓ Per-feature perturbation parameters")
    print(f"  ✓ Better categorical and ordinal handling")
    print(f"  ✓ More robust error handling")
    
    # Create overall summary across all pieces
    overall_summary = {
        'experiment': f'integrated_final_pipeline',
        'timestamp': timestamp,
        'n_pieces': 5,
        'n_folds_per_piece': 5,
        'total_original_samples': len(X),
        'samples_per_piece': [len(piece_data['X']) for piece_data in data_pieces],
        'total_selected_models': sum(piece['n_models'] for piece in all_pieces_results),
        'total_folds': 25,  # 5 pieces × 5 folds
        'models_per_fold': 12,  # 12 selected models per fold
        'iterations_per_fold': 100,
        'results_per_iteration': 101,  # 1 old + 100 new (individual noisy datasets)
        'expected_validation_results': 252500,  # 5 pieces × 5 folds × 100 iterations × 101 results
        'expected_final_results': 300,  # 25 folds × ~12 models per fold
        'output_directory': output_dir
    }
    
    with open(f"{output_dir}/overall_summary.json", 'w') as f:
        json.dump(overall_summary, f, indent=2, default=str)
    
    print(f"\n{'='*80}")
    print(f"=== ALL 5 PIECES COMPLETE! ===")
    print(f"{'='*80}")
    print(f"All files saved to: {output_dir}/")
    print(f"Each piece has 5 folds, each fold has its own directory with complete results:")
    
    # Group results by piece
    piece_results = {}
    for result in all_pieces_results:
        piece = result['piece']
        if piece not in piece_results:
            piece_results[piece] = []
        piece_results[piece].append(result)
    
    for piece_idx in sorted(piece_results.keys()):
        piece_folds = piece_results[piece_idx]
        total_models = sum(fold['n_models'] for fold in piece_folds)
        print(f"  Piece {piece_idx}: {len(piece_folds)} folds, {total_models} total selected models")
        for fold in piece_folds:
            print(f"    Fold {fold['fold']}: {fold['n_models']} selected models")
    
    print(f"Total selected models across all pieces and folds: {sum(piece['n_models'] for piece in all_pieces_results)}")
    print(f"Overall summary: {output_dir}/overall_summary.json")
    
    # Create consolidated final results file
    print(f"\n--- Creating Consolidated Final Results ---")
    all_final_test_results = []
    
    for result in all_pieces_results:
        if result['final_test_results']:
            all_final_test_results.extend(result['final_test_results'])
    
    if all_final_test_results:
        final_results_df = pd.DataFrame(all_final_test_results)
        final_results_path = f"{output_dir}/consolidated_final_test_results.csv"
        final_results_df.to_csv(final_results_path, index=False)
        
        print(f"Consolidated final test results saved to: {final_results_path}")
        print(f"Final results: {len(final_results_df)} rows")
        print(f"Expected: ~300 rows (25 folds × ~12 models per fold)")
        
        # Print detailed summary of final results
        print(f"\n{'='*80}")
        print(f"Final Results Summary")
        print(f"{'='*80}")
        print(f"Total models tested on final test set: {len(final_results_df)}")
        print(f"Methods: {final_results_df['method'].value_counts().to_dict()}")
        print(f"Evaluation types: {final_results_df['evaluation_type'].value_counts().to_dict()}")
        
        # Show comparison between old and new methods for each metric
        if 'old' in final_results_df['method'].values and 'new' in final_results_df['method'].values:
            old_results = final_results_df[final_results_df['method'] == 'old']
            new_results = final_results_df[final_results_df['method'] == 'new']
            
            print(f"\n{'='*40}")
            print(f"Method Comparison by Metric")
            print(f"{'='*40}")
            
            # F1 Score Comparison
            print("\nF1 Score Performance:")
            old_f1 = old_results[old_results['evaluation_type'] == 'f1']
            new_f1 = new_results[new_results['evaluation_type'] == 'f1_25p']
            if not old_f1.empty and not new_f1.empty:
                print(f"  Old method (naive):")
                print(f"    Avg F1: {old_f1['f1_score'].mean():.4f} ± {old_f1['f1_score'].std():.4f}")
                print(f"    Avg Precision: {old_f1['precision'].mean():.4f} ± {old_f1['precision'].std():.4f}")
                print(f"    Avg Recall: {old_f1['recall'].mean():.4f} ± {old_f1['recall'].std():.4f}")
                print(f"  New method (PVF):")
                print(f"    Avg F1: {new_f1['f1_score'].mean():.4f} ± {new_f1['f1_score'].std():.4f}")
                print(f"    Avg Precision: {new_f1['precision'].mean():.4f} ± {new_f1['precision'].std():.4f}")
                print(f"    Avg Recall: {new_f1['recall'].mean():.4f} ± {new_f1['recall'].std():.4f}")
            
            # IE Score Comparison for each gamma
            print("\nIE Score Performance:")
            for gamma in [0.1, 0.3, 0.5, 0.7, 0.9]:
                ie_col = f'IE_{int(gamma*100)}p'
                print(f"\n  {ie_col}:")
                
                old_ie = old_results[old_results['evaluation_type'] == ie_col]
                new_ie = new_results[new_results['evaluation_type'] == f'{ie_col}_25p']
                
                if not old_ie.empty and not new_ie.empty:
                    print(f"    Old method (naive):")
                    print(f"      Avg IE: {old_ie[ie_col].mean():.4f} ± {old_ie[ie_col].std():.4f}")
                    print(f"      Avg F1: {old_ie['f1_score'].mean():.4f} ± {old_ie['f1_score'].std():.4f}")
                    print(f"    New method (PVF):")
                    print(f"      Avg IE: {new_ie[ie_col].mean():.4f} ± {new_ie[ie_col].std():.4f}")
                    print(f"      Avg F1: {new_ie['f1_score'].mean():.4f} ± {new_ie['f1_score'].std():.4f}")
            
            # Save summary to file
            summary_path = f"{output_dir}/method_comparison_summary.txt"
            with open(summary_path, 'w') as f:
                f.write("Method Comparison Summary\n")
                f.write("=======================\n\n")
                f.write(f"Total models: {len(final_results_df)}\n")
                f.write(f"Old method models: {len(old_results)}\n")
                f.write(f"New method models: {len(new_results)}\n\n")
                
                # Write F1 comparisons
                f.write("F1 Score Performance\n")
                f.write("-------------------\n")
                if not old_f1.empty and not new_f1.empty:
                    f.write(f"Old method (naive):\n")
                    f.write(f"  Avg F1: {old_f1['f1_score'].mean():.4f} ± {old_f1['f1_score'].std():.4f}\n")
                    f.write(f"  Avg Precision: {old_f1['precision'].mean():.4f} ± {old_f1['precision'].std():.4f}\n")
                    f.write(f"  Avg Recall: {old_f1['recall'].mean():.4f} ± {old_f1['recall'].std():.4f}\n")
                    f.write(f"New method (PVF):\n")
                    f.write(f"  Avg F1: {new_f1['f1_score'].mean():.4f} ± {new_f1['f1_score'].std():.4f}\n")
                    f.write(f"  Avg Precision: {new_f1['precision'].mean():.4f} ± {new_f1['precision'].std():.4f}\n")
                    f.write(f"  Avg Recall: {new_f1['recall'].mean():.4f} ± {new_f1['recall'].std():.4f}\n\n")
                
                # Write IE comparisons
                f.write("IE Score Performance\n")
                f.write("-------------------\n")
                for gamma in [0.1, 0.3, 0.5, 0.7, 0.9]:
                    ie_col = f'IE_{int(gamma*100)}p'
                    f.write(f"\n{ie_col}:\n")
                    
                    old_ie = old_results[old_results['evaluation_type'] == ie_col]
                    new_ie = new_results[new_results['evaluation_type'] == f'{ie_col}_25p']
                    
                    if not old_ie.empty and not new_ie.empty:
                        f.write(f"  Old method (naive):\n")
                        f.write(f"    Avg IE: {old_ie[ie_col].mean():.4f} ± {old_ie[ie_col].std():.4f}\n")
                        f.write(f"    Avg F1: {old_ie['f1_score'].mean():.4f} ± {old_ie['f1_score'].std():.4f}\n")
                        f.write(f"  New method (PVF):\n")
                        f.write(f"    Avg IE: {new_ie[ie_col].mean():.4f} ± {new_ie[ie_col].std():.4f}\n")
                        f.write(f"    Avg F1: {new_ie['f1_score'].mean():.4f} ± {new_ie['f1_score'].std():.4f}\n")
            
            print(f"\nDetailed comparison summary saved to: {summary_path}")
    else:
        print("No final test results available.")

if __name__ == "__main__":
    import time
    start_time = time.time()

    # Original breast cancer pipeline
    noise_add_stds = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5]
    
    print(f"Numerical sigma values to test: {noise_add_stds}")
    print(f"Total experiments: {len(noise_add_stds)}")
    print("="*80)
    
    for i, noise_add_std in enumerate(noise_add_stds, 1):
        print(f"\n{'='*80}")
        print(f"=== EXPERIMENT {i}/{len(noise_add_stds)}: Numerical Sigma = {noise_add_std} ===")
        print(f"{'='*80}")
        
        try:
            main_integrated_pipeline(
                noise_add_std=noise_add_std,
                nominal_xi=0.9,
                ordinal_xi=0.9,
                ordinal_lambda=1.0
            )
            print(f"\nExperiment {i}/{len(noise_add_stds)} completed successfully!")
        except Exception as e:
            print(f"\nExperiment {i}/{len(noise_add_stds)} failed with error: {e}")
            print("Continuing with next experiment...")
        
        print(f"\n{'='*80}")
        print(f"=== EXPERIMENT {i}/{len(noise_add_stds)} COMPLETE ===")
        print(f"{'='*80}")
    
    print(f"\n{'='*80}")
    print("=== ALL BREAST CANCER EXPERIMENTS COMPLETE ===")
    print("="*80)
    print("Check the output directories for results:")
    for noise_add_std in noise_add_stds:
        print(f"  - Numerical Sigma {noise_add_std}: integrated_final_pipeline_results_*")

    end_time = time.time()
    elapsed_time = end_time - start_time  # time in seconds
    print(f"Breast Cancer Experiment completed in {elapsed_time / 60:.2f} minutes")


