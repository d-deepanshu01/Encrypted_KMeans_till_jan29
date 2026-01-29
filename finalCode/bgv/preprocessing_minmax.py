# preprocessing_1_10.py - Two-Stage Preprocessing for BGV with MinMax [1, 10]
# Stage 1: MinMax [1, 10] scaling (matches Liu PHE, Standard K-Means, CKKS)
# Stage 2: Fixed-point scaling for integer conversion

import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler


class MinMaxScaler_1_10:
    """Custom scaler for [1, 10] range"""
    def __init__(self):
        self.scaler = MinMaxScaler()
    
    def fit(self, X):
        self.scaler.fit(X)
        return self
    
    def transform(self, X):
        # Scale to [0, 1] then shift to [1, 10]
        scaled_01 = self.scaler.transform(X)
        return scaled_01 * 9 + 1
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X):
        # Reverse [1, 10] → [0, 1] → original
        scaled_01 = (X - 1) / 9
        return self.scaler.inverse_transform(scaled_01)


def preprocess_for_bgv(data, scaler, scaling_factor, fit_scaler=False, 
                       plaintext_modulus=None, verbose=False):
    """
    Two-stage preprocessing for BGV encryption.
    
    Stage 1: MinMax [1, 10] scaling (matches other methods)
    Stage 2: Fixed-point scaling to integers
    
    Parameters:
    -----------
    data : np.ndarray
        Raw data (n_samples, n_features)
    scaler : MinMaxScaler_1_10 or None
        Fitted scaler (or None to create new one)
    scaling_factor : int
        Fixed-point scaling factor (e.g., 10**4 or 10**5)
    fit_scaler : bool
        Whether to fit the scaler
    plaintext_modulus : int, optional
        BGV plaintext modulus for validation
    verbose : bool
        Print debug information
    
    Returns:
    --------
    scaled_integers : np.ndarray
        Integer-scaled data ready for BGV encryption
    scaler : MinMaxScaler_1_10
        Fitted scaler (for inverse transform)
    """
    
    if verbose:
        print("\n" + "="*80)
        print("BGV TWO-STAGE PREPROCESSING")
        print("="*80)
    
    # Stage 1: MinMax [1, 10] scaling (ML preprocessing)
    if fit_scaler:
        if verbose:
            print("\nStage 1: Applying Min-Max scaling to [1, 10]...")
            print("(Matches Standard K-Means, CKKS, and Liu PHE)")
        
        scaler = MinMaxScaler_1_10()
        scaled_1_10 = scaler.fit_transform(data)
    else:
        if scaler is None:
            raise ValueError("Must provide scaler if fit_scaler=False")
        scaled_1_10 = scaler.transform(data)
    
    if verbose:
        print(f"After Stage 1: Range [{scaled_1_10.min():.3f}, {scaled_1_10.max():.3f}]")
        print(f"✓ All features in [1, 10] range")
    
    # Stage 2: Fixed-point scaling (integer conversion for BGV)
    if verbose:
        print(f"\nStage 2: Converting to integers (×{scaling_factor:,})...")
    
    scaled_integers = np.round(scaled_1_10 * scaling_factor).astype(np.int64)
    
    if verbose:
        print(f"After Stage 2: Integer range [{scaled_integers.min():,}, {scaled_integers.max():,}]")
    
    # Validation: Check if values fit in plaintext modulus
    if plaintext_modulus:
        max_abs_val = np.abs(scaled_integers).max()
        threshold = plaintext_modulus // 2
        
        if verbose:
            print(f"\nValidation:")
            print(f"  Max absolute value: {max_abs_val:,}")
            print(f"  Plaintext modulus threshold: {threshold:,}")
        
        if max_abs_val >= threshold:
            print(f"  ⚠ WARNING: Max value {max_abs_val:,} close to modulus limit {threshold:,}")
            print(f"  ⚠ Consider using smaller scaling_factor or larger plaintext_modulus")
        else:
            margin = (threshold - max_abs_val) / threshold * 100
            if verbose:
                print(f"  ✓ Values fit with {margin:.1f}% margin")
    
    if verbose:
        print("="*80 + "\n")
    
    return scaled_integers, scaler


def postprocess_from_bgv(scaled_integers, scaler, scaling_factor, verbose=False):
    """
    Reverse two-stage preprocessing.
    
    Stage 2 (Reverse): Integers → [1, 10]
    Stage 1 (Reverse): [1, 10] → Original units
    
    Parameters:
    -----------
    scaled_integers : np.ndarray
        Integer-scaled data from BGV
    scaler : MinMaxScaler_1_10
        Fitted scaler from preprocessing
    scaling_factor : int
        Fixed-point scaling factor used in preprocessing
    verbose : bool
        Print debug information
    
    Returns:
    --------
    original_values : np.ndarray
        Data in original units
    """
    
    if verbose:
        print("\n" + "="*80)
        print("BGV TWO-STAGE POSTPROCESSING (Reverse)")
        print("="*80)
    
    # Reverse Stage 2: Integers → [1, 10]
    if verbose:
        print(f"\nReverse Stage 2: Dividing by {scaling_factor:,}...")
    
    scaled_1_10 = scaled_integers / scaling_factor
    
    if verbose:
        print(f"After Reverse Stage 2: Range [{scaled_1_10.min():.3f}, {scaled_1_10.max():.3f}]")
    
    # Reverse Stage 1: [1, 10] → Original
    if verbose:
        print(f"\nReverse Stage 1: Min-Max inverse transform...")
    
    original_values = scaler.inverse_transform(scaled_1_10)
    
    if verbose:
        print(f"After Reverse Stage 1: Range [{original_values.min():.3f}, {original_values.max():.3f}]")
        print(f"✓ Restored to original units")
        print("="*80 + "\n")
    
    return original_values


def save_scaler(scaler, filepath):
    """Save scaler to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(scaler, f)


def load_scaler(filepath):
    """Load scaler from file"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


# Example usage
if __name__ == "__main__":
    print("=" * 80)
    print("BGV TWO-STAGE PREPROCESSING DEMO - MinMax [1, 10]")
    print("=" * 80)
    
    # Create sample data
    np.random.seed(42)
    sample_data = np.random.randn(5, 3) * 10 + 50  # Mean ~50, std ~10
    
    print("\nOriginal data:")
    print(sample_data)
    print(f"Range: [{sample_data.min():.3f}, {sample_data.max():.3f}]")
    
    # Two-stage preprocessing
    scaling_factor = 10**4
    plaintext_modulus = 1032193
    
    scaled_integers, scaler = preprocess_for_bgv(
        data=sample_data,
        scaler=None,
        scaling_factor=scaling_factor,
        fit_scaler=True,
        plaintext_modulus=plaintext_modulus,
        verbose=True
    )
    
    print("\nScaled integers (ready for BGV encryption):")
    print(scaled_integers)
    
    # Two-stage postprocessing
    reconstructed = postprocess_from_bgv(
        scaled_integers=scaled_integers,
        scaler=scaler,
        scaling_factor=scaling_factor,
        verbose=True
    )
    
    print("\nReconstructed data:")
    print(reconstructed)
    
    # Check reconstruction error
    error = np.abs(sample_data - reconstructed)
    print(f"\nReconstruction error:")
    print(f"  Max error: {error.max():.6f}")
    print(f"  Mean error: {error.mean():.6f}")
    print(f"  Relative error: {(error / np.abs(sample_data)).mean() * 100:.3f}%")
    
    if error.max() < 0.001:
        print("\n✅ Perfect reconstruction!")
    else:
        print(f"\n✓ Good reconstruction (error within {error.max():.6f})")
    
    print("\n" + "=" * 80)
    print("COMPARISON: MinMax [1, 10] vs StandardScaler")
    print("=" * 80)
    
    print("\nMinMax [1, 10] Advantages:")
    print("  ✅ Equal feature contribution (all in [1, 10])")
    print("  ✅ No zero values (better for encryption)")
    print("  ✅ All positive values (simpler arithmetic)")
    print("  ✅ Fair comparison with other methods")
    print("  ✅ Matches Liu PHE, Standard K-Means, CKKS")
    
    print("\nStandardScaler Issues:")
    print("  ❌ Unequal feature scales (different ranges)")
    print("  ❌ Contains zeros and negatives")
    print("  ❌ Features dominate differently in distances")
    
    print("\n" + "=" * 80)