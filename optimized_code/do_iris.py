import socket
import json
import numpy as np
import random
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
import sys
import time
import psutil
import threading
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, 
                            v_measure_score, homogeneity_score, completeness_score)
import pickle
import zlib

# Performance monitoring class
class PerformanceMonitor:
    def __init__(self):
        self.cpu_samples = []
        self.rtt_measurements = []
        self.iteration_times = []
        self.monitoring = False
        self.monitor_thread = None
        self.start_time = None
        
    def start_monitoring(self):
        """Start CPU monitoring in background thread"""
        self.monitoring = True
        self.start_time = time.time()
        self.monitor_thread = threading.Thread(target=self._monitor_cpu)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
            
    def _monitor_cpu(self):
        """Background thread to monitor CPU usage"""
        while self.monitoring:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            timestamp = time.time() - self.start_time
            self.cpu_samples.append({
                'timestamp': timestamp,
                'cpu_percent': cpu_percent
            })
            time.sleep(0.5)
            
    def record_rtt(self, operation_type: str, rtt_time: float):
        """Record round trip time for an operation"""
        self.rtt_measurements.append({
            'operation': operation_type,
            'rtt_seconds': rtt_time,
            'timestamp': time.time() - self.start_time if self.start_time else 0
        })
        
    def record_iteration_time(self, iteration: int, duration: float):
        """Record iteration processing time"""
        self.iteration_times.append({
            'iteration': iteration,
            'duration_seconds': duration,
            'timestamp': time.time() - self.start_time if self.start_time else 0
        })
        
    def get_statistics(self):
        """Get performance statistics"""
        cpu_stats = {
            'avg_cpu': np.mean([s['cpu_percent'] for s in self.cpu_samples]) if self.cpu_samples else 0,
            'max_cpu': np.max([s['cpu_percent'] for s in self.cpu_samples]) if self.cpu_samples else 0,
            'min_cpu': np.min([s['cpu_percent'] for s in self.cpu_samples]) if self.cpu_samples else 0
        }
        
        rtt_stats = {
            'avg_rtt': np.mean([r['rtt_seconds'] for r in self.rtt_measurements]) if self.rtt_measurements else 0,
            'max_rtt': np.max([r['rtt_seconds'] for r in self.rtt_measurements]) if self.rtt_measurements else 0,
            'min_rtt': np.min([r['rtt_seconds'] for r in self.rtt_measurements]) if self.rtt_measurements else 0,
            'total_operations': len(self.rtt_measurements)
        }
        
        return {
            'cpu_stats': cpu_stats,
            'rtt_stats': rtt_stats,
            'total_runtime': time.time() - self.start_time if self.start_time else 0,
            'total_iterations': len(self.iteration_times)
        }

def generate_liu_key(m: int) -> np.ndarray:
    """Generate Liu's encryption keys as NumPy array"""
    if m < 3:
        raise ValueError("m must be at least 3")
    
    keys = np.zeros((m, 3))
    t_nonzero_index = random.randint(0, m-2)
    
    keys[:, 0] = np.random.uniform(0.5, 2.0, m)
    keys[:, 1] = np.random.uniform(-0.5, 0.5, m)
    keys[t_nonzero_index, 2] = random.uniform(0.8, 1.2)
    
    last_sum = np.sum(keys[-1])
    if abs(last_sum) < 0.1:
        keys[-1, 0] += 0.5
    
    return keys

def encrypt_value_vectorized(values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Vectorized encryption"""
    m = len(keys)
    n = len(values)
    
    r = np.random.uniform(-0.1, 0.1, (n, m))
    t_nonzero_pos = np.where(np.abs(keys[:-1, 2]) > 1e-10)[0][0]
    e = np.zeros((n, m))
    
    for i in range(m-1):
        ki, si, ti = keys[i]
        if i == t_nonzero_pos:
            e[:, i] = ki * ti * values + si * r[:, i]
        else:
            e[:, i] = si * r[:, i]
    
    km, sm, tm = keys[-1]
    e[:, -1] = (km + sm + tm) * r[:, -1]
    
    return e

def decrypt_values_batch(encrypted_batch: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Batch decryption"""
    t_nonzero_pos = np.where(np.abs(keys[:-1, 2]) > 1e-10)[0][0]
    
    km, sm, tm = keys[-1]
    denominator = km + sm + tm
    rm_array = encrypted_batch[:, -1] / denominator
    
    ki, si, ti = keys[t_nonzero_pos]
    noise_component = si * rm_array
    values = (encrypted_batch[:, t_nonzero_pos] - noise_component) / (ki * ti)
    
    return values

def test_encryption_decryption(keys: np.ndarray, test_values: List[float] = None):
    """Test encryption/decryption"""
    if test_values is None:
        test_values = [1.0, -5.5, 42.7, 0.0, 25.0, 45.0, 30.0, 50.0, 60.0, 70.0]
    
    print(f"[DATA OWNER] Testing encryption/decryption...")
    
    test_array = np.array(test_values)
    encrypted = encrypt_value_vectorized(test_array, keys)
    decrypted = decrypt_values_batch(encrypted, keys)
    
    errors = np.abs(test_array - decrypted)
    max_error = np.max(errors)
    
    print(f"[DATA OWNER] Max decryption error: {max_error:.2e}")
    
    if max_error > 0.1:
        print("[DATA OWNER] WARNING: Large decryption errors detected!")
        return False
    else:
        print("[DATA OWNER] Encryption/decryption test PASSED!")
        return True

def encrypt_dataset(data: pd.DataFrame, keys: np.ndarray) -> np.ndarray:
    """Encrypt dataset - NO UDM"""
    print("[DATA OWNER] Encrypting dataset (NO UDM - direct approach)...")
    
    data_array = data.values
    n, d = data_array.shape
    m = len(keys)
    
    encrypted_data = np.zeros((n, d, m))
    for attr_idx in range(d):
        encrypted_data[:, attr_idx, :] = encrypt_value_vectorized(data_array[:, attr_idx], keys)
    
    print(f"[DATA OWNER] Encrypted {n} records with {d} attributes (NO UDM storage)")
    print(f"[DATA OWNER] Memory saved: ~{n*n*d*m*8/(1024*1024):.1f} MB (no UDM)")
    
    return encrypted_data

def decrypt_and_find_minimum_distances_batch(encrypted_distances: np.ndarray, 
                                             keys: np.ndarray) -> np.ndarray:
    """Batch distance decryption and assignment"""
    n_points, n_clusters, n_attrs, m = encrypted_distances.shape
    decrypted_distances = np.zeros((n_points, n_clusters, n_attrs))
    
    for cluster_idx in range(n_clusters):
        for attr_idx in range(n_attrs):
            encrypted_batch = encrypted_distances[:, cluster_idx, attr_idx, :]
            decrypted_distances[:, cluster_idx, attr_idx] = np.abs(
                decrypt_values_batch(encrypted_batch, keys)
            )
    
    total_distances = np.sum(decrypted_distances, axis=2)
    assignments = np.argmin(total_distances, axis=1)
    
    return assignments

def decrypt_sums_compute_means_reencrypt_batch(cluster_sums: np.ndarray, 
                                               cluster_sizes: np.ndarray,
                                               keys: np.ndarray) -> np.ndarray:
    """Batch centroid calculation"""
    k, d, m = cluster_sums.shape
    encrypted_centroids = np.zeros((k, d, m))
    
    for attr_idx in range(d):
        decrypted_sums = decrypt_values_batch(cluster_sums[:, attr_idx, :], keys)
        means = np.where(cluster_sizes > 0, decrypted_sums / cluster_sizes, 0.0)
        encrypted_centroids[:, attr_idx, :] = encrypt_value_vectorized(means, keys)
    
    return encrypted_centroids

def calculate_purity(labels_true, labels_pred):
    """Calculate clustering purity"""
    contingency_matrix = pd.crosstab(labels_pred, labels_true)
    purity = np.sum(np.max(contingency_matrix.values, axis=1)) / np.sum(contingency_matrix.values)
    return purity

def print_clustering_metrics(true_labels, predicted_labels, dataset_name):
    """Print comprehensive clustering validation metrics"""
    print("\n" + "=" * 80)
    print(f"CLUSTERING QUALITY METRICS - {dataset_name}")
    print("=" * 80)
    
    # Adjusted Rand Index
    ari = adjusted_rand_score(true_labels, predicted_labels)
    print(f"\n✓ Adjusted Rand Index (ARI):        {ari:.4f}")
    print(f"  Range: [-1, 1], Best: 1.0")
    if ari > 0.7:
        print(f"  Interpretation: ✅ EXCELLENT - Strong agreement with true labels")
    elif ari > 0.5:
        print(f"  Interpretation: ✓ GOOD - Moderate agreement")
    elif ari > 0.3:
        print(f"  Interpretation: ⚠ MODERATE - Weak agreement")
    else:
        print(f"  Interpretation: ❌ POOR - Little agreement")
    
    # Normalized Mutual Information
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    print(f"\n✓ Normalized Mutual Info (NMI):     {nmi:.4f}")
    print(f"  Range: [0, 1], Best: 1.0")
    if nmi > 0.7:
        print(f"  Interpretation: ✅ EXCELLENT - High information overlap")
    elif nmi > 0.5:
        print(f"  Interpretation: ✓ GOOD")
    elif nmi > 0.3:
        print(f"  Interpretation: ⚠ MODERATE")
    else:
        print(f"  Interpretation: ❌ POOR")
    
    # V-Measure
    v_measure = v_measure_score(true_labels, predicted_labels)
    print(f"\n✓ V-Measure:                        {v_measure:.4f}")
    print(f"  Harmonic mean of homogeneity and completeness")
    
    # Homogeneity and Completeness
    homogeneity = homogeneity_score(true_labels, predicted_labels)
    completeness = completeness_score(true_labels, predicted_labels)
    print(f"\n✓ Homogeneity:                      {homogeneity:.4f}")
    print(f"  (Each cluster contains only members of a single class)")
    print(f"✓ Completeness:                     {completeness:.4f}")
    print(f"  (All members of a class are in the same cluster)")
    
    # Purity
    purity = calculate_purity(true_labels, predicted_labels)
    print(f"\n✓ Purity:                           {purity:.4f}")
    print(f"  Range: [0, 1], Best: 1.0")
    
    # Contingency table
    print("\n" + "-" * 80)
    print("CONTINGENCY TABLE (Predicted Cluster vs True Label)")
    print("-" * 80)
    contingency = pd.crosstab(predicted_labels, true_labels, 
                              rownames=['Predicted'], colnames=['True'])
    print(contingency)
    print("\n(Each row = cluster, each column = true class)")
    print("(Ideal: Each row has one large number, rest zeros)")
    
    # Overall assessment
    print("\n" + "=" * 80)
    print("OVERALL ASSESSMENT")
    print("=" * 80)
    
    avg_score = (ari + nmi + v_measure + purity) / 4
    
    print(f"Average Score: {avg_score:.4f}")
    
    if avg_score > 0.7:
        print(f"\n✅ EXCELLENT - Optimized Liu PHE working perfectly!")
        print(f"   The secure k-means produces high-quality clusters that")
        print(f"   match the true labels very well. This proves correctness!")
    elif avg_score > 0.5:
        print(f"\n✓ GOOD - Algorithm shows strong performance")
        print(f"   Results are acceptable for encrypted clustering.")
    elif avg_score > 0.3:
        print(f"\n⚠ MODERATE - Algorithm needs investigation")
        print(f"   Consider different K values or check implementation.")
    else:
        print(f"\n❌ POOR - Algorithm may have issues")
        print(f"   Results suggest potential implementation problems.")
    
    print("=" * 80 + "\n")
    
    return {
        'ari': ari,
        'nmi': nmi,
        'v_measure': v_measure,
        'homogeneity': homogeneity,
        'completeness': completeness,
        'purity': purity,
        'avg_score': avg_score
    }

def plot_comparison(data, labels_true, labels_pred, centroids, 
                   attribute_names, dataset_name, save_path=None):
    """Plot true labels vs predicted clusters side by side"""
    try:
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        # Use PCA if > 2 dimensions
        if data_array.shape[1] > 2:
            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(data_array)
            centroids_2d = pca.transform(np.array(centroids))
            xlabel = f'PC1 ({pca.explained_variance_ratio_[0]:.1%})'
            ylabel = f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'
        else:
            data_2d = data_array
            centroids_2d = np.array(centroids)
            xlabel = attribute_names[0]
            ylabel = attribute_names[1]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: True labels
        unique_true = np.unique(labels_true)
        colors1 = plt.cm.Set1(np.linspace(0, 1, len(unique_true)))
        
        for i, label in enumerate(unique_true):
            mask = (labels_true == label)
            ax1.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c=[colors1[i]], marker='o', label=f'True: {label}', 
                       alpha=0.7, s=80, edgecolors='black', linewidths=0.5)
        
        ax1.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax1.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax1.set_title(f'{dataset_name} - TRUE LABELS', fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=11, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Plot 2: Predicted clusters
        unique_pred = np.unique(labels_pred)
        colors2 = plt.cm.Set2(np.linspace(0, 1, len(unique_pred)))
        
        for i, label in enumerate(unique_pred):
            mask = (labels_pred == label)
            ax2.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c=[colors2[i]], marker='s', label=f'Cluster {label}', 
                       alpha=0.7, s=80, edgecolors='black', linewidths=0.5)
        
        # Plot centroids
        ax2.scatter(centroids_2d[:, 0], centroids_2d[:, 1], 
                   c='red', marker='X', s=400, linewidths=3, 
                   label='Centroids', edgecolors='darkred', zorder=10)
        
        ax2.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax2.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax2.set_title(f'{dataset_name} - PREDICTED (Optimized Liu PHE)', 
                     fontsize=14, fontweight='bold')
        ax2.legend(loc='best', fontsize=11, framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        plt.suptitle('Optimized Liu PHE K-Means: Petal Features Only', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[DATA OWNER] Comparison plot saved: {save_path}")
        
        plt.close()
        
    except Exception as e:
        print(f"[DATA OWNER] Error creating visualization: {e}")

def save_results_to_csv(original_dataset: pd.DataFrame, cluster_assignments: Dict[str, List[int]], 
                       final_centroids: List[Dict[str, float]], performance_stats: Dict,
                       output_filename: str = "clustering_results.csv"):
    """Save clustering results and performance metrics to CSV files"""
    try:
        results_df = original_dataset.copy()
        
        cluster_column = []
        for record_idx in range(len(original_dataset)):
            assigned_cluster = None
            for cluster_id, members in cluster_assignments.items():
                if record_idx in members:
                    assigned_cluster = int(cluster_id)
                    break
            cluster_column.append(assigned_cluster)
        
        results_df['Cluster_Assignment'] = cluster_column
        
        results_df.to_csv(output_filename, index=False)
        print(f"[DATA OWNER] Results saved to {output_filename}")
        
        centroids_df = pd.DataFrame(final_centroids)
        centroids_df.index.name = 'Cluster_ID'
        centroids_filename = output_filename.replace('.csv', '_centroids.csv')
        centroids_df.to_csv(centroids_filename)
        print(f"[DATA OWNER] Centroids saved to {centroids_filename}")
        
        performance_df = pd.DataFrame([performance_stats])
        performance_filename = output_filename.replace('.csv', '_performance.csv')
        performance_df.to_csv(performance_filename, index=False)
        print(f"[DATA OWNER] Performance metrics saved to {performance_filename}")
        
        print(f"\n--- Results Summary ---")
        print(f"Total records processed: {len(results_df)}")
        print(f"Number of clusters: {len(final_centroids)}")
        print(f"Cluster distribution:")
        for cluster_id in sorted(cluster_assignments.keys()):
            count = len(cluster_assignments[cluster_id])
            print(f"  Cluster {cluster_id}: {count} records")
        
    except Exception as e:
        print(f"[DATA OWNER] Error saving results: {e}")

def plot_clusters(data, labels, centroids, iteration, attribute_names, save_path=None):
    """Plot clusters using PCA for dimensionality reduction if needed"""
    try:
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        if data_array.shape[1] > 2:
            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(data_array)
            centroids_array = np.array(centroids)
            centroids_2d = pca.transform(centroids_array)
            xlabel = f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)'
            ylabel = f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)'
        else:
            data_2d = data_array
            centroids_2d = np.array(centroids)
            xlabel = attribute_names[0] if len(attribute_names) > 0 else 'Feature 1'
            ylabel = attribute_names[1] if len(attribute_names) > 1 else 'Feature 2'
        
        plt.figure(figsize=(12, 8))
        plt.title(f'Optimized Liu PHE K-Means (Petal Features)', fontsize=16, fontweight='bold')
        
        unique_labels = np.unique(labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            if label == -1:
                color = 'black'
                marker = 'x'
                label_name = 'Noise'
            else:
                color = colors[i]
                marker = 'o'
                label_name = f'Cluster {label}'
            
            mask = (labels == label)
            plt.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c=[color], marker=marker, label=label_name, alpha=0.7, s=50)
        
        plt.scatter(centroids_2d[:, 0], centroids_2d[:, 1], 
                   c='red', marker='X', s=300, linewidths=2, 
                   label='Centroids', edgecolors='darkred')
        
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        n_clusters = len(unique_labels)
        n_points = len(data_2d)
        stats_text = f'Optimized Liu PHE - Clusters: {n_clusters}, Points: {n_points}'
        plt.figtext(0.02, 0.02, stats_text, 
                   fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f"[DATA OWNER] Cluster plot saved to: {save_path}")
        
        plt.close()
        
        print(f"[DATA OWNER] Cluster visualization created for {n_points} points in {n_clusters} clusters")
        
        return save_path if save_path else None
        
    except Exception as e:
        print(f"[DATA OWNER] Error creating cluster visualization: {e}")
        unique_labels, counts = np.unique(labels, return_counts=True)
        print(f"[DATA OWNER] Cluster distribution: {dict(zip(unique_labels, counts))}")
        return None

HOST = 'localhost'
PORT = 12345

class CorrectDataOwner:
    """
    OPTIMIZED Liu PHE Data Owner - IRIS PETAL FEATURES ONLY
    
    - NO UDM (direct distance computation)
    - Vectorized operations for performance
    - PETAL FEATURES ONLY (matching standard baseline)
    - Automatic validation with metrics
    - Comparison plots
    """
    def __init__(self, dataset_path: str):
        """Initialize the Data Owner - PETAL FEATURES ONLY for Iris"""
        try:
            self.original_dataset = pd.read_csv(dataset_path)
            self.dataset = self.original_dataset.copy()
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset not found at '{dataset_path}'. Please provide a valid path.")
        except Exception as e:
            raise ValueError(f"Error loading dataset: {e}")
        
        # Check for label column (for validation)
        self.true_labels = None
        self.label_column = None
        self.has_labels = False
        
        for col in ['species', 'label', 'class', 'target']:
            if col in self.dataset.columns:
                self.label_column = col
                self.has_labels = True
                
                # Extract and convert labels
                labels = self.dataset[col]
                if labels.dtype == 'object':
                    unique_labels = labels.unique()
                    label_map = {label: i for i, label in enumerate(unique_labels)}
                    self.true_labels = labels.map(label_map).values
                    print(f"\n[VALIDATION MODE] Found label column: '{col}'")
                    print(f"[VALIDATION MODE] Label mapping: {label_map}")
                else:
                    self.true_labels = labels.values
                    print(f"\n[VALIDATION MODE] Found numeric label column: '{col}'")
                
                print(f"[VALIDATION MODE] Classes: {np.unique(self.true_labels)}")
                print(f"[VALIDATION MODE] Will compute ARI, NMI, Purity after clustering")
                
                # Remove label column from features
                self.dataset = self.dataset.drop(col, axis=1)
                break
        
        if not self.has_labels:
            print("\n[NORMAL MODE] No label column found - standard clustering mode")
        
        # ✅ USE ONLY PETAL FEATURES (matching standard baseline)
        self.all_columns = list(self.dataset.columns)
        
        # Try multiple column name patterns for petal features
        petal_patterns = {
            'petal_length': ['petal_length', 'petal length', 'petal length (cm)', 'PetalLength'],
            'petal_width': ['petal_width', 'petal width', 'petal width (cm)', 'PetalWidth']
        }
        
        # Find actual column names
        available_features = []
        for feature_type, patterns in petal_patterns.items():
            for pattern in patterns:
                if pattern in self.dataset.columns:
                    available_features.append(pattern)
                    break
        
        if len(available_features) < 2:
            print(f"[DATA OWNER] ERROR: Could not find petal columns. Found: {available_features}")
            print(f"[DATA OWNER] Available columns: {list(self.dataset.columns)}")
            raise ValueError("Petal features not found in dataset!")
        
        print(f"[DATA OWNER] Feature selection: {available_features} (matching standard baseline)")
        
        # Keep only petal features
        self.dataset = self.dataset[available_features]
        self.attribute_names = available_features
        
        # Scale the selected features to [1, 10]
        self.scale_info = {}
        for col in self.attribute_names:
            col_min = self.dataset[col].min()
            col_max = self.dataset[col].max()
            self.scale_info[col] = {'min': col_min, 'max': col_max}
            
            if col_min == col_max:
                self.dataset[col] = 5.5
            else:
                self.dataset[col] = ((self.dataset[col] - col_min) / (col_max - col_min)) * 9 + 1

        self.keys = None
        self.performance_monitor = PerformanceMonitor()
        
        print("\n=== OPTIMIZED LIU PHE K-MEANS (NO UDM, PETAL ONLY) ===")
        print("Dataset Information:")
        print(f"  Shape: {self.dataset.shape}")
        print(f"  Original columns: {self.all_columns}")
        print(f"  Selected petal features: {self.attribute_names}")
        print(f"  Raw data range (Petal only): [{self.original_dataset[self.attribute_names].values.min():.3f}, {self.original_dataset[self.attribute_names].values.max():.3f}]")
        print(f"  Sample data (scaled to [1,10]):")
        print(self.dataset.head())
        print("=" * 50)

    def _send_json_compressed(self, sock, data):
        """Send compressed JSON/pickle data"""
        try:
            start_time = time.time()
            
            if any(isinstance(v, np.ndarray) for v in data.values()):
                message = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                message = json.dumps(data, default=str).encode('utf-8')
            
            if len(message) > 10000:
                message = zlib.compress(message, level=6)
                compressed = True
            else:
                compressed = False
            
            header = len(message).to_bytes(4, 'big') + (1 if compressed else 0).to_bytes(1, 'big')
            sock.sendall(header + message)
            
            rtt_time = time.time() - start_time
            operation_type = data.get('type', 'unknown')
            self.performance_monitor.record_rtt(f"send_{operation_type}", rtt_time)
            
        except Exception as e:
            print(f"[DATA OWNER] Error sending data: {e}")
            raise

    def _receive_json_compressed(self, sock):
        """Receive compressed JSON/pickle data"""
        try:
            start_time = time.time()
            
            header = sock.recv(5)
            if not header or len(header) < 5:
                return None
            
            message_len = int.from_bytes(header[:4], 'big')
            compressed = bool(header[4])
            
            chunks = []
            bytes_recd = 0
            
            while bytes_recd < message_len:
                chunk = sock.recv(min(message_len - bytes_recd, 8192))
                if not chunk:
                    raise RuntimeError("Socket connection broken")
                chunks.append(chunk)
                bytes_recd += len(chunk)
            
            message = b''.join(chunks)
            
            if compressed:
                message = zlib.decompress(message)
            
            try:
                data = pickle.loads(message)
            except:
                data = json.loads(message.decode('utf-8'))
            
            rtt_time = time.time() - start_time
            operation_type = data.get('type', 'unknown')
            self.performance_monitor.record_rtt(f"receive_{operation_type}", rtt_time)
            
            return data
        
        except Exception as e:
            print(f"[DATA OWNER] Error receiving data: {e}")
            return None

    def _reverse_scale_centroids(self, centroids_array: np.ndarray) -> List[Dict[str, float]]:
        """Reverse scale centroids back to original data range"""
        original_centroids = []
        k, d = centroids_array.shape
        
        for i in range(k):
            original_centroid = {}
            for j, attr in enumerate(self.attribute_names):
                scaled_value = centroids_array[i, j]
                if attr in self.scale_info:
                    scale_min = self.scale_info[attr]['min']
                    scale_max = self.scale_info[attr]['max']
                    if scale_max == scale_min:
                        original_value = scale_min
                    else:
                        original_value = ((scaled_value - 1) / 9) * (scale_max - scale_min) + scale_min
                    original_centroid[attr] = original_value
                else:
                    original_centroid[attr] = scaled_value
            original_centroids.append(original_centroid)
        
        return original_centroids

    def start_server(self, k: int, m: int = 4, output_file: str = "results.csv"):
        """Start OPTIMIZED data owner server - NO UDM, PETAL ONLY"""
        
        if len(self.attribute_names) == 0:
            raise ValueError("No numeric attributes found in dataset!")
        
        self.performance_monitor.start_monitoring()
        
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            server_socket.bind((HOST, PORT))
            server_socket.listen(1)
            print(f"\n[DATA OWNER] Server listening on {HOST}:{PORT}")
            print(f"[DATA OWNER] Waiting for third party connection...")
            
            conn, addr = server_socket.accept()
            print(f"[DATA OWNER] Connected to {addr}")
            
            # Encrypt dataset (NO UDM!)
            setup_start = time.time()
            print(f"\n[DATA OWNER] Encrypting dataset (NO UDM, petal features only)...")
            
            self.keys = generate_liu_key(m)
            test_encryption_decryption(self.keys)
            
            encrypted_data = encrypt_dataset(self.dataset[self.attribute_names], self.keys)
            
            setup_time = time.time() - setup_start
            print(f"[DATA OWNER] Setup completed in {setup_time:.2f} seconds")
            
            initial_data = {
                'type': 'initial_data',
                'encrypted_dataset': encrypted_data,
                'k': k,
                'num_records': len(encrypted_data),
                'num_attributes': len(self.attribute_names),
                'attribute_names': self.attribute_names
            }
            
            self._send_json_compressed(conn, initial_data)
            print("[DATA OWNER] Sent encrypted dataset to third party (NO UDM, petal features!)")
            if self.has_labels:
                print("[DATA OWNER] NOTE: Labels NOT sent to third party (validation mode)")
            
            # Main communication loop
            iteration = 0
            final_cluster_assignments = None
            final_centroids_encrypted = None
            
            while True:
                request = self._receive_json_compressed(conn)
                if request is None:
                    print("[DATA OWNER] Third party disconnected")
                    break
                
                iteration_start = time.time()
                
                if request['type'] == 'minimum_distance_request':
                    print(f"[DATA OWNER] Processing distance request (batch)")
                    encrypted_distances = request['encrypted_distances']
                    assignments = decrypt_and_find_minimum_distances_batch(encrypted_distances, self.keys)
                    
                    response = {
                        'type': 'cluster_assignments',
                        'assignments': assignments
                    }
                    self._send_json_compressed(conn, response)
                
                elif request['type'] == 'centroid_mean_request':
                    iteration += 1
                    print(f"[DATA OWNER] Iteration {iteration}: Computing centroids (decrypt, mean, re-encrypt)")
                    cluster_sums = request['cluster_sums']
                    cluster_sizes = request['cluster_sizes']
                    
                    encrypted_centroids = decrypt_sums_compute_means_reencrypt_batch(
                        cluster_sums, cluster_sizes, self.keys
                    )
                    
                    response = {
                        'type': 'encrypted_centroids',
                        'centroids': encrypted_centroids
                    }
                    self._send_json_compressed(conn, response)
                    
                    iteration_time = time.time() - iteration_start
                    self.performance_monitor.record_iteration_time(iteration, iteration_time)
                    print(f"[DATA OWNER] Iteration {iteration} processed in {iteration_time:.3f} seconds")
                
                elif request['type'] == 'final_results':
                    print(f"\n[DATA OWNER] Received final clustering results")
                    print(f"[DATA OWNER] Clustering completed in {request.get('iterations', 'unknown')} iterations")
                    
                    final_cluster_assignments = request['cluster_assignments']
                    final_centroids_encrypted = request['final_centroids']
                    
                    print("\n--- Final Cluster Assignments ---")
                    for cluster_id, members in sorted(final_cluster_assignments.items()):
                        cluster_id = int(cluster_id)
                        member_list = members
                        if len(member_list) > 10:
                            print(f"Cluster {cluster_id}: {len(member_list)} members - {member_list[:10]}...")
                        else:
                            print(f"Cluster {cluster_id}: {len(member_list)} members - {member_list}")

                    # Decrypt final centroids
                    print(f"\n--- Final Centroids (Decrypted - Petal Features) ---")
                    k, d, m = final_centroids_encrypted.shape
                    
                    final_centroids_decrypted = np.zeros((k, d))
                    for attr_idx in range(d):
                        final_centroids_decrypted[:, attr_idx] = decrypt_values_batch(
                            final_centroids_encrypted[:, attr_idx, :], self.keys
                        )
                    
                    print(f"Petal features: {self.attribute_names}")
                    for cluster_id in range(k):
                        centroid_dict = dict(zip(self.attribute_names, 
                                                np.round(final_centroids_decrypted[cluster_id], 2)))
                        print(f"Cluster {cluster_id}: {centroid_dict}")
                    
                    break
                
                else:
                    print(f"[DATA OWNER] Unknown request type: {request['type']}")
                    break
        
        except Exception as e:
            print(f"[DATA OWNER] Server error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.performance_monitor.stop_monitoring()
            perf_stats = self.performance_monitor.get_statistics()
            
            print(f"\n=== PERFORMANCE SUMMARY ===")
            print(f"Total Runtime: {perf_stats['total_runtime']:.2f} seconds")
            print(f"Total Iterations: {perf_stats['total_iterations']}")
            print(f"\nCPU Usage:")
            print(f"  Average: {perf_stats['cpu_stats']['avg_cpu']:.2f}%")
            print(f"  Maximum: {perf_stats['cpu_stats']['max_cpu']:.2f}%")
            print(f"\nNetwork RTT:")
            print(f"  Average: {perf_stats['rtt_stats']['avg_rtt']*1000:.2f} ms")
            print(f"  Maximum: {perf_stats['rtt_stats']['max_rtt']*1000:.2f} ms")
            print(f"  Total Operations: {perf_stats['rtt_stats']['total_operations']}")
            
            # Save results
            if final_cluster_assignments is not None and final_centroids_decrypted is not None:
                try:
                    original_centroids = self._reverse_scale_centroids(final_centroids_decrypted)
                    
                    # VALIDATION METRICS (if labels available)
                    if self.has_labels:
                        print(f"\n{'='*80}")
                        print(f"VALIDATION MODE - Computing Clustering Quality Metrics")
                        print(f"{'='*80}")
                        
                        # Get predicted labels
                        predicted_labels = np.zeros(len(self.original_dataset), dtype=int)
                        for cluster_id, members in final_cluster_assignments.items():
                            for member in members:
                                predicted_labels[member] = int(cluster_id)
                        
                        # Compute metrics
                        metrics = print_clustering_metrics(
                            self.true_labels, 
                            predicted_labels, 
                            f"OPTIMIZED LIU PHE (PETAL) - {self.label_column.upper() if self.label_column else 'DATASET'}"
                        )
                        
                        # Save metrics
                        metrics_df = pd.DataFrame([metrics])
                        metrics_filename = output_file.replace('.csv', '_metrics.csv')
                        metrics_df.to_csv(metrics_filename, index=False)
                        print(f"[VALIDATION] Metrics saved to {metrics_filename}")
                        
                        # Create comparison visualization
                        comparison_plot_path = output_file.replace('.csv', '_comparison.png')
                        original_numeric_data = self.original_dataset[self.attribute_names]
                        
                        centroid_values = []
                        for centroid_dict in original_centroids:
                            centroid_values.append([centroid_dict[attr] for attr in self.attribute_names])
                        
                        plot_comparison(
                            original_numeric_data,
                            self.true_labels,
                            predicted_labels,
                            centroid_values,
                            self.attribute_names,
                            f"OPTIMIZED LIU PHE (PETAL) - {self.label_column.upper() if self.label_column else 'DATASET'}",
                            comparison_plot_path
                        )
                    
                    # Regular results saving
                    save_results_to_csv(
                        self.original_dataset,
                        final_cluster_assignments, 
                        original_centroids,
                        perf_stats,
                        output_file
                    )
                    
                    # Add true labels to results if available
                    if self.has_labels:
                        results_df = pd.read_csv(output_file)
                        results_df['True_Label'] = self.true_labels
                        results_df.to_csv(output_file, index=False)
                        print(f"[VALIDATION] True labels added to {output_file}")
                    
                    # Create visualization
                    print(f"\n[DATA OWNER] Creating cluster visualization...")
                    try:
                        original_numeric_data = self.original_dataset[self.attribute_names]
                        
                        labels = []
                        for record_idx in range(len(self.original_dataset)):
                            assigned_cluster = -1
                            for cluster_id, members in final_cluster_assignments.items():
                                if record_idx in members:
                                    assigned_cluster = int(cluster_id)
                                    break
                            labels.append(assigned_cluster)
                        
                        labels = np.array(labels)
                        
                        centroid_values = []
                        for centroid_dict in original_centroids:
                            centroid_values.append([centroid_dict[attr] for attr in self.attribute_names])
                        
                        plot_filename = output_file.replace('.csv', '_cluster_plot.png')
                        
                        plot_clusters(
                            data=original_numeric_data,
                            labels=labels, 
                            centroids=centroid_values,
                            iteration=perf_stats['total_iterations'],
                            attribute_names=self.attribute_names,
                            save_path=plot_filename
                        )
                        
                    except Exception as viz_error:
                        print(f"[DATA OWNER] Visualization error: {viz_error}")
                    
                except Exception as save_error:
                    print(f"[DATA OWNER] Error saving results: {save_error}")
            
            # Save detailed performance data
            try:
                if self.performance_monitor.rtt_measurements:
                    rtt_df = pd.DataFrame(self.performance_monitor.rtt_measurements)
                    rtt_filename = output_file.replace('.csv', '_rtt_details.csv')
                    rtt_df.to_csv(rtt_filename, index=False)
                    print(f"[DATA OWNER] RTT details saved to {rtt_filename}")
                
                if self.performance_monitor.cpu_samples:
                    cpu_df = pd.DataFrame(self.performance_monitor.cpu_samples)
                    cpu_filename = output_file.replace('.csv', '_cpu_details.csv')
                    cpu_df.to_csv(cpu_filename, index=False)
                    print(f"[DATA OWNER] CPU usage details saved to {cpu_filename}")
                
                if self.performance_monitor.iteration_times:
                    iter_df = pd.DataFrame(self.performance_monitor.iteration_times)
                    iter_filename = output_file.replace('.csv', '_iteration_times.csv')
                    iter_df.to_csv(iter_filename, index=False)
                    print(f"[DATA OWNER] Iteration times saved to {iter_filename}")
                    
            except Exception as detail_save_error:
                print(f"[DATA OWNER] Error saving detailed performance data: {detail_save_error}")
            
            try:
                conn.close()
                server_socket.close()
                print("[DATA OWNER] Server shutdown complete")
            except:
                pass

if __name__ == "__main__":
    print("=" * 80)
    print("OPTIMIZED LIU PHE - IRIS PETAL FEATURES ONLY")
    print("PETAL FEATURES ONLY (matching standard baseline)")
    print("=" * 80)
    print("- NO UDM (direct distance computation)")
    print("- Vectorized operations for performance")
    print("- Auto-detects labels & computes metrics")
    print("- Comparison plots (True vs Predicted)")
    print("=" * 80)
    
    # Configuration
    K_CLUSTERS = 3
    ENCRYPTION_DIMENSION = 4
    DATASET_PATH = '../optimized_code/iris.csv'
    OUTPUT_FILE = 'optimized_liu_iris_results.csv'
    
    try:
        owner = CorrectDataOwner(dataset_path=DATASET_PATH)
        owner.start_server(k=K_CLUSTERS, m=ENCRYPTION_DIMENSION, output_file=OUTPUT_FILE)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        sys.exit(1)