from pipeline_breast_cancer import (compute_ie, 
                                       generate_multiple_noisy_datasets_improved, 
                                       infer_feature_kinds, 
                                       create_perturbation_params, 
                                       safe_smote_balance, 
                                       evaluate_model, 
                                       train_decision_tree,
                                       stratified_subsample)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
import json
from datetime import datetime
import os

FRACTIONS = [0.1, 0.3, 0.5, 0.7, 0.9]
IE_COLS = [f"IE_{int(f*100)}p" for f in FRACTIONS]

def load_data():
    """Load and prepare the cervical cancer dataset"""
    data = pd.read_csv('cervical_cancer_cleaned.csv')
    feature_columns = [col for col in data.columns if col not in ['Hinselmann', 'Schiller', 'Citology', 'Biopsy', 'Hinselmann_binary', 'Schiller_binary', 'Citology_binary', 'Biopsy_binary']]
    X = data[feature_columns].values
    y = data['Schiller'].values
    return X, y, feature_columns

# ['Hinselmann', 'Schiller', 'Citology', 'Biopsy', 'Hinselmann_binary', 'Schiller_binary', 'Citology_binary', 'Biopsy_binary']

def main_integrated_pipeline(noise_add_std=0.1, nominal_xi=0.3, ordinal_xi=0.2, ordinal_lambda=1.0):
    """Main integrated pipeline with the new perturbation approach"""
    print(f"=== Integrated Final Pipeline: 6 Data Pieces, Each with 100 samples, 5 folds (4 train + 1 validation), 12 best models ===")
    print(f"=== Using NEW PERTURBATION APPROACH ===")
    print(f"=== Noise Added Std: {noise_add_std} ===")
    print(f"=== Nominal Xi: {nominal_xi} ===")
    print(f"=== Ordinal Xi: {ordinal_xi}, Lambda: {ordinal_lambda} ===")
    print("Expected output: 303,000 validation results (6 pieces × 5 folds × 100 iterations × 101 results per iteration)")
    
    X, y, feature_names = load_data()
    data = pd.read_csv('cervical_cancer_cleaned.csv')
    
    # Pre-Step: Split the original data into 6 pieces stratified by y
    print("=== Pre-Step: Splitting Original Data into 6 Pieces ===")
    
    skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=42)
    data_pieces = []
    
    for piece_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_piece = X[train_idx]
        y_piece = y[train_idx]
        data_piece = data.iloc[train_idx].reset_index(drop=True)
        
        data_pieces.append({
            'piece_idx': piece_idx,
            'X': X_piece,
            'y': y_piece,
            'data': data_piece,
            'indices': train_idx  # Store indices for external test set creation
        })
        
        print(f"Piece {piece_idx}: {len(X_piece)} samples, class distribution: {np.bincount(y_piece)}")
    
    # Create external test sets (union of other 5 pieces for each piece)
    external_test_sets = []
    for i, current_piece in enumerate(data_pieces):
        # Combine other 5 pieces for testing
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
    output_dir = f"cervical_cancer_cleaned_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Store overall results
    all_pieces_results = []
    
    # Run the complete pipeline for each data piece
    for piece_idx, piece_data in enumerate(data_pieces, 1):
        print(f"\n{'='*80}")
        print(f"=== PROCESSING DATA PIECE {piece_idx}/6 ===")
        print(f"{'='*80}")
        
        X_piece, y_piece, data_piece = piece_data['X'], piece_data['y'], piece_data['data']
        
        # Step 1: Get exactly 100 stratified samples from this piece
        print(f"\n--- Step 1: Selecting 100 samples from Piece {piece_idx} ---")
        
        if len(X_piece) < 100:
            print(f"Error: Piece {piece_idx} has only {len(X_piece)} samples, but we need exactly 100 samples.")
            continue
        elif len(X_piece) == 100:
            X_100, y_100 = X_piece, y_piece
            data_100 = data_piece
            X_test_final, y_test_final = np.array([]), np.array([])
            data_test_final = pd.DataFrame()
            print(f"Using all {len(X_piece)} samples from Piece {piece_idx} (exactly 100)")
        else:
            X_100, X_test_final, y_100, y_test_final, data_100, data_test_final = train_test_split(
                X_piece, y_piece, data_piece, train_size=100, random_state=42, stratify=y_piece
            )
            print(f"Selected exactly 100 samples from Piece {piece_idx} for training/validation, {len(X_test_final)} samples for final testing")
        
        print(f"Training/validation set class distribution: {np.bincount(y_100)}")
        if len(y_test_final) > 0:
            print(f"Final test set class distribution: {np.bincount(y_test_final)}")
        
        # Step 2: Split the 100 samples into 5 folds
        print(f"\n--- Step 2: Creating 5 folds for Piece {piece_idx} ---")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        all_indices = list(skf.split(X_100, y_100))
        
        piece_output_dir = f"{output_dir}/piece_{piece_idx}"
        os.makedirs(piece_output_dir, exist_ok=True)
        
        all_validation_results = []
        all_models_across_folds = []
        
        # Run cross-validation for each fold
        for fold_idx in range(5):
            print(f"\n=== Processing Piece {piece_idx}, Fold {fold_idx + 1}/5 ===")
            
            train_indices = all_indices[fold_idx][0]
            val_indices = all_indices[fold_idx][1]
            
            X_train_fold = X_100[train_indices]
            y_train_fold = y_100[train_indices]
            X_val_fold = X_100[val_indices]
            y_val_fold = y_100[val_indices]
            data_train_fold = data_100.iloc[train_indices].reset_index(drop=True)
            data_val_fold = data_100.iloc[val_indices].reset_index(drop=True)
            
            print(f"Piece {piece_idx}, Fold {fold_idx + 1}: Train size: {X_train_fold.shape[0]}, Validation size: {X_val_fold.shape[0]}")
            
            # === NEW: Infer feature kinds and create perturbation parameters ===
            feature_kinds = infer_feature_kinds(data_val_fold, feature_names)
            perturbation_params = create_perturbation_params(
                features=feature_names,
                kinds=feature_kinds,
                noise_add_std=noise_add_std,
                nominal_xi=nominal_xi,
                ordinal_xi=ordinal_xi,
                ordinal_lambda=ordinal_lambda,
                data=data_val_fold
            )
            
            print(f"Feature kinds: {dict(zip(feature_names, feature_kinds))}")
            
            # Step 3: Sample 70% of training folds 100 times
            all_results = []
            all_models = []
            
            for iteration in range(100):
                print(f"  Piece {piece_idx}, Fold {fold_idx + 1}, Iteration {iteration+1}/100")
                
                # Take stratified subsample with deterministic seeding
                seed = 42 + 1000*piece_idx + 100*fold_idx + iteration
                X_train_sample, y_train_sample, sample_indices = stratified_subsample(
                    X_train_fold, y_train_fold, 
                    subsample_fraction=0.7,
                    random_state=seed
                )
                data_train_sample = data_train_fold.iloc[sample_indices].reset_index(drop=True)
                
                # Scale and train model
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train_sample)
                
                X_res, y_res = safe_smote_balance(X_train_scaled, y_train_sample, random_state=iteration)
                params = {'max_depth': 4, 'min_samples_split': 2, 'min_samples_leaf': 1}
                model = train_decision_tree(X_res, y_res, params)
                
                model_info = {
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'iteration': iteration + 1,
                    'model': model,
                    'scaler': scaler,  # Store the scaler with the model
                    'feature_names': feature_names,
                    'training_params': params,
                    'random_state': iteration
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
                    y_noisy = data_val_fold['Schiller'].values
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
            
            # 1. Old method - Best F1 score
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
            
            # 2. Old method - Best IE for each fraction
            for col in IE_COLS:
                if not old_df.empty and col in old_df.columns:
                    # Check if the column has any non-NaN values
                    non_na_count = old_df[col].notna().sum()
                    
                    if non_na_count > 0:
                        best_old_ie = old_df.loc[old_df[col].idxmax()]
                        selected_models_for_fold.append({
                            'piece': piece_idx,
                            'fold': fold_idx + 1,
                            'category': f'old_best_{col}',
                            'iteration': best_old_ie['iteration'],
                            'method': 'old',
                            'evaluation_type': col,
                            'feature_names': best_old_ie['feature_names'],
                            'f1_score': best_old_ie['f1_score'],
                            'precision': best_old_ie['precision'],
                            'recall': best_old_ie['recall'],
                            'ie_values': {ie_col: best_old_ie.get(ie_col, 'N/A') for ie_col in IE_COLS},
                            'n_class_1_in_val': best_old_ie['n_class_1_in_val'],
                            'val_set_size': best_old_ie['val_set_size']
                        })
                        print(f"  Old method - Best {col}: {best_old_ie[col]:.4f} (Iteration {best_old_ie['iteration']})")
                    else:
                        print(f"  Old method - Skipping {col}: all values are NaN")
            
            # 3. New method - Calculate 25th percentile for each iteration and select best
            if not new_df.empty:
                # Group by iteration and calculate 25th percentile for each metric
                new_25p_results = []
                
                for iteration in new_df['iteration'].unique():
                    iteration_data = new_df[new_df['iteration'] == iteration]
                    
                    # Calculate 25th percentile for each metric
                    f1_25p = np.percentile(iteration_data['f1_score'], 25)
                    precision_25p = np.percentile(iteration_data['precision'], 25)
                    recall_25p = np.percentile(iteration_data['recall'], 25)
                    accuracy_25p = np.percentile(iteration_data['accuracy'], 25)
                    
                    # Calculate 25th percentile for each IE metric
                    ie_25p_values = {}
                    for ie_col in IE_COLS:
                        ie_values = iteration_data[ie_col].dropna()
                        if len(ie_values) > 0:
                            ie_25p_values[ie_col] = np.percentile(ie_values, 25)
                        else:
                            ie_25p_values[ie_col] = float('nan')
                    
                    # Get feature names from the first row of this iteration
                    first_row = iteration_data.iloc[0]
                    
                    new_25p_results.append({
                        'piece': piece_idx,
                        'fold': fold_idx + 1,
                        'iteration': iteration,
                        'feature_names': first_row['feature_names'],
                        'n_features_used': first_row['n_features_used'],
                        'method': 'new',
                        'f1_score': f1_25p,
                        'accuracy': accuracy_25p,
                        'precision': precision_25p,
                        'recall': recall_25p,
                        'n_class_1_in_val': first_row['n_class_1_in_val'],
                        'val_set_size': first_row['val_set_size'],
                        **ie_25p_values
                    })
                
                # Convert to DataFrame for easier selection
                new_25p_df = pd.DataFrame(new_25p_results)
                
                # 3a. New method - Best F1 score (25th percentile)
                if not new_25p_df.empty:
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
                
                # 3b. New method - Best IE for each fraction (25th percentile)
                for col in IE_COLS:
                    if not new_25p_df.empty and col in new_25p_df.columns:
                        non_na_count = new_25p_df[col].notna().sum()
                        
                        if non_na_count > 0:
                            best_new_ie = new_25p_df.loc[new_25p_df[col].idxmax()]
                            selected_models_for_fold.append({
                                'piece': piece_idx,
                                'fold': fold_idx + 1,
                                'category': f'new_best_{col}_25p',
                                'iteration': best_new_ie['iteration'],
                                'method': 'new',
                                'evaluation_type': f'{col}_25p',
                                'feature_names': best_new_ie['feature_names'],
                                'f1_score': best_new_ie['f1_score'],
                                'precision': best_new_ie['precision'],
                                'recall': best_new_ie['recall'],
                                'ie_values': {ie_col: best_new_ie.get(ie_col, 'N/A') for ie_col in IE_COLS},
                                'n_class_1_in_val': best_new_ie['n_class_1_in_val'],
                                'val_set_size': best_new_ie['val_set_size']
                            })
                            print(f"  New method - Best {col} 25p: {best_new_ie[col]:.4f} (Iteration {best_new_ie['iteration']})")
                        else:
                            print(f"  New method - Skipping {col}: all values are NaN")
            
            print(f"\nSelected {len(selected_models_for_fold)} models for Piece {piece_idx}, Fold {fold_idx + 1}")
            
            # Step 6: Test these 12 models on the external test set (other 7 pieces)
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
                
                # Find the corresponding model
                model_found = False
                for model in all_models:
                    if (model['fold'] == model_info['fold'] and 
                        model['iteration'] == model_info['iteration']):
                        trained_model = model['model']
                        trained_scaler = model['scaler']
                        model_found = True
                        break
                
                if not model_found:
                    print(f"    Warning: Model not found for fold {model_info['fold']}, iteration {model_info['iteration']}")
                    continue
                
                # Get feature information
                feature_importance = trained_model.feature_importances_
                used_features_mask = feature_importance > 0
                n_features_used = int(np.sum(used_features_mask))
                used_feature_names = [feature_names[j] for j in range(len(feature_names)) if used_features_mask[j]]
                feature_names_str = ';'.join(used_feature_names)
                
                # Scale final test data using the same scaler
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
                # Save original results (chronological order)
                final_test_df = pd.DataFrame(final_test_results_for_fold)
                final_test_path = f"{fold_dir}/final_test_results.csv"
                final_test_df.to_csv(final_test_path, index=False)
                print(f"\nFinal test results for Piece {piece_idx}, Fold {fold_idx + 1} saved to: {final_test_path}")
                
                # Save organized results (new and old approach rows next to each other)
                organized_final_test_df = pd.DataFrame(organized_final_test_results_for_fold)
                organized_final_test_path = f"{fold_dir}/final_test_results_organized.csv"
                organized_final_test_df.to_csv(organized_final_test_path, index=False)
                print(f"Organized final test results for Piece {piece_idx}, Fold {fold_idx + 1} saved to: {organized_final_test_path}")
            
            # Save selected models summary for this fold
            selected_models_summary_for_fold = []
            for model_info in selected_models_for_fold:
                selected_models_summary_for_fold.append({
                    'piece': piece_idx,
                    'fold': fold_idx + 1,
                    'category': model_info['category'],
                    'iteration': model_info['iteration'],
                    'method': model_info['method'],
                    'evaluation_type': model_info['evaluation_type'],
                    'feature_names': model_info['feature_names'],
                    'f1_score': model_info['f1_score'],
                    'precision': model_info['precision'],
                    'recall': model_info['recall'],
                    'IE_10p': model_info['ie_values'].get('IE_10p', 'N/A'),
                    'IE_30p': model_info['ie_values'].get('IE_30p', 'N/A'),
                    'IE_50p': model_info['ie_values'].get('IE_50p', 'N/A'),
                    'IE_70p': model_info['ie_values'].get('IE_70p', 'N/A'),
                    'IE_90p': model_info['ie_values'].get('IE_90p', 'N/A'),
                    'n_class_1_in_val': model_info['n_class_1_in_val'],
                    'val_set_size': model_info['val_set_size']
                })
            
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
        'n_pieces': 6,
        'n_folds_per_piece': 5,
        'total_original_samples': len(X),
        'samples_per_piece': [len(piece['X']) for piece in data_pieces],
        'total_selected_models': sum(piece['n_models'] for piece in all_pieces_results),
        'total_folds': 30,  # 6 pieces × 5 folds
        'models_per_fold': 12,  # 12 selected models per fold
        'iterations_per_fold': 100,
        'results_per_iteration': 101,  # 1 old + 100 new (individual noisy datasets)
        'expected_validation_results': 303000,  # 6 pieces × 5 folds × 100 iterations × 101 results
        'expected_final_results': 360,  # 40 folds × ~12 models per fold
        'output_directory': output_dir
    }
    
    with open(f"{output_dir}/overall_summary.json", 'w') as f:
        json.dump(overall_summary, f, indent=2, default=str)
    
    print(f"\n{'='*80}")
    print(f"=== ALL 6 PIECES COMPLETE! ===")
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
        print(f"Expected: ~360 rows (30 folds × ~12 models per fold)")
        
        # Print summary of final results
        print(f"\nFinal Results Summary:")
        print(f"  Total models tested on final test set: {len(final_results_df)}")
        print(f"  Methods: {final_results_df['method'].value_counts().to_dict()}")
        print(f"  Evaluation types: {final_results_df['evaluation_type'].value_counts().to_dict()}")
        
        # Show comparison between old and new methods
        if 'old' in final_results_df['method'].values and 'new' in final_results_df['method'].values:
            old_results = final_results_df[final_results_df['method'] == 'old']
            new_results = final_results_df[final_results_df['method'] == 'new']
            
            print(f"\nMethod Comparison (Final Test Set):")
            print(f"  Old method models: {len(old_results)}")
            print(f"  New method models: {len(new_results)}")
            
            if not old_results.empty and not new_results.empty:
                print(f"  Old method avg F1: {old_results['f1_score'].mean():.4f}")
                print(f"  New method avg F1: {new_results['f1_score'].mean():.4f}")
    else:
        print("No final test results available.")


if __name__ == "__main__":
    import time
    start_time = time.time()
    # Original heart disease pipeline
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
    print("=== ALL CERVICAL CANCER EXPERIMENTS COMPLETE ===")
    print("="*80)
    print("Check the output directories for results:")
    for noise_add_std in noise_add_stds:
        print(f"  - Numerical Sigma {noise_add_std}: integrated_final_pipeline_results_*")
    
    end_time = time.time()
    elapsed_time = end_time - start_time  # time in seconds
    print(f"Cervical Cancer Experiment completed in {elapsed_time / 60:.2f} minutes")