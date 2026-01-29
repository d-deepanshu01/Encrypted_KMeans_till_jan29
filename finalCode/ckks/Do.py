import tenseal as ts
import socket
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, 
                            v_measure_score, homogeneity_score, completeness_score)
from utils import send_msg, recv_msg, HOST, PORT
import time
import psutil
import threading
import matplotlib.pyplot as plt


# ✅ Custom scaler for [1, 10] range (matches Liu PHE and Standard K-Means)
class MinMaxScaler_1_10:
    """Custom scaler for [1, 10] range (matches Liu PHE)"""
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


class PerformanceMonitor:
    def __init__(self):
        self.cpu_samples = []
        self.rtt_measurements = []
        self.iteration_times = []
        self.monitoring = False
        self.monitor_thread = None
        self.start_time = None
        
    def start_monitoring(self):
        self.monitoring = True
        self.start_time = time.time()
        self.monitor_thread = threading.Thread(target=self._monitor_cpu)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
            
    def _monitor_cpu(self):
        while self.monitoring:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            timestamp = time.time() - self.start_time
            self.cpu_samples.append({'timestamp': timestamp, 'cpu_percent': cpu_percent})
            time.sleep(0.5)
            
    def record_rtt(self, operation_type: str, rtt_time: float):
        self.rtt_measurements.append({
            'operation': operation_type,
            'rtt_seconds': rtt_time,
            'timestamp': time.time() - self.start_time if self.start_time else 0
        })
        
    def record_iteration_time(self, iteration: int, duration: float):
        self.iteration_times.append({
            'iteration': iteration,
            'duration_seconds': duration,
            'timestamp': time.time() - self.start_time if self.start_time else 0
        })
        
    def get_statistics(self):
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
    
    ari = adjusted_rand_score(true_labels, predicted_labels)
    print(f"\n✓ Adjusted Rand Index (ARI):        {ari:.4f}")
    print(f"  Range: [-1, 1], Best: 1.0")
    if ari > 0.7:
        print(f"  Interpretation: ✅ EXCELLENT - Strong agreement")
    elif ari > 0.5:
        print(f"  Interpretation: ✓ GOOD - Moderate agreement")
    else:
        print(f"  Interpretation: ⚠ Needs improvement")
    
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    print(f"\n✓ Normalized Mutual Info (NMI):     {nmi:.4f}")
    
    v_measure = v_measure_score(true_labels, predicted_labels)
    print(f"\n✓ V-Measure:                        {v_measure:.4f}")
    
    homogeneity = homogeneity_score(true_labels, predicted_labels)
    completeness = completeness_score(true_labels, predicted_labels)
    print(f"\n✓ Homogeneity:                      {homogeneity:.4f}")
    print(f"✓ Completeness:                     {completeness:.4f}")
    
    purity = calculate_purity(true_labels, predicted_labels)
    print(f"\n✓ Purity:                           {purity:.4f}")
    
    avg_score = (ari + nmi + v_measure + purity) / 4
    print(f"\n{'='*80}")
    print(f"OVERALL ASSESSMENT: {avg_score:.4f}")
    if avg_score > 0.7:
        print(f"✅ EXCELLENT - CKKS optimization working!")
    elif avg_score > 0.5:
        print(f"✓ GOOD - Acceptable performance")
    else:
        print(f"⚠ MODERATE - May need more tuning")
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
    """Plot true labels vs predicted clusters"""
    try:
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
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
        
        # True labels
        unique_true = np.unique(labels_true)
        colors1 = plt.cm.Set1(np.linspace(0, 1, len(unique_true)))
        
        for i, label in enumerate(unique_true):
            mask = (labels_true == label)
            ax1.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c=[colors1[i]], marker='o', label=f'True: {label}', 
                       alpha=0.7, s=80, edgecolors='black', linewidths=0.5)
        
        ax1.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax1.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax1.set_title(f'TARGET', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # Predicted clusters
        unique_pred = np.unique(labels_pred)
        colors2 = plt.cm.Set2(np.linspace(0, 1, len(unique_pred)))
        
        for i, label in enumerate(unique_pred):
            mask = (labels_pred == label)
            ax2.scatter(data_2d[mask, 0], data_2d[mask, 1], 
                       c=[colors2[i]], marker='s', label=f'Cluster {label}', 
                       alpha=0.7, s=80, edgecolors='black', linewidths=0.5)
        
        ax2.scatter(centroids_2d[:, 0], centroids_2d[:, 1], 
                   c='red', marker='X', s=400, linewidths=3, 
                   label='Centroids', edgecolors='darkred')
        
        ax2.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax2.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax2.set_title(f'PREDICTED', 
                     fontsize=14, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('Secure K Means: CKKS Approach (CHUNKED)', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[DO] Comparison plot saved: {save_path}")
        
        plt.close()
        
    except Exception as e:
        print(f"[DO] Comparison plot error: {e}")

def plot_clusters(data, labels, centroids, iteration, attribute_names, save_path=None):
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
        plt.title(f'Secure K-Means: CKKS Approach', fontsize=16, fontweight='bold')
        
        unique_labels = np.unique(labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            if label == -1:
                color, marker, label_name = 'black', 'x', 'Unassigned'
            else:
                color, marker, label_name = colors[i], 'o', f'Cluster {label}'
            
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
        
        stats_text = f'CKKS Approach - Clusters: {len(unique_labels)}, Points: {len(data_2d)}'
        plt.figtext(0.02, 0.02, stats_text, fontsize=10, 
                   bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[DO] Plot saved: {save_path}")
        
        plt.close()
        return save_path
        
    except Exception as e:
        print(f"[DO] Visualization error: {e}")
        return None

class SecureDataOwner:
    """
    OPTIMIZED SECURE Data Owner with TRANSMISSION
    
    Purpose: Production clustering on any dataset (labeled or unlabeled)
    Works with ANY CSV file - Iris, custom datasets, etc.
    
    Optimizations:
    1. Manhattan distance (avoids squaring noise amplification)
    2. Stronger encryption parameters (16384, [60,50,50,50,50,60], 2^50)
    3. MinMax [1, 10] scaling (matches Liu PHE and Standard K-Means)
    4. Inverse transform to get centroids in original units
    5. CHUNKED TRANSMISSION (prevents memory exhaustion)
    6. Auto-validation if labels present (bonus, not main purpose)
    """
    def __init__(self, csv_path, k):
        self.k = k
        self.scaler = None
        self.data, self.numeric_columns = self._load_and_scale_data(csv_path)
        
        # Optional: Check for label column
        self.true_labels = None
        self.label_column = None
        self.has_labels = False
        
        for col in ['species', 'label', 'class', 'target']:
            if col in self.original_data.columns:
                self.label_column = col
                self.has_labels = True
                
                labels = self.original_data[col]
                if labels.dtype == 'object':
                    unique_labels = labels.unique()
                    label_map = {label: i for i, label in enumerate(unique_labels)}
                    self.true_labels = labels.map(label_map).values
                    print(f"\n[INFO] Found label column: '{col}' (will compute quality metrics)")
                    print(f"[INFO] Label mapping: {label_map}")
                else:
                    self.true_labels = labels.values
                    print(f"\n[INFO] Found numeric label column: '{col}'")
                
                print(f"[INFO] Classes: {np.unique(self.true_labels)}")
                break
        
        if not self.has_labels:
            print("\n[CLUSTERING MODE] No label column - standard unsupervised clustering")
        
        self.context = None
        self.secret_key = None
        self.initial_centroids = self._get_initial_centroids()
        self._setup_encryption_optimized()
        self.performance_monitor = PerformanceMonitor()

    def _load_and_scale_data(self, csv_path):
        print(f"[DO] Loading: {csv_path}")
        try:
            df = pd.read_csv(csv_path)
            self.original_data = df.copy()
        except FileNotFoundError:
            print(f"[DO] ERROR: Dataset not found: {csv_path}")
            exit(1)
        
        # Remove label columns FIRST
        label_columns = ['species', 'label', 'class', 'target']
        
        for col in label_columns:
            if col in df.columns:
                print(f"[DO] Detected label column: '{col}' - removing from features")
                df = df.drop(col, axis=1)
                break
            
        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) == 0:
            print("[DO] ERROR: No numeric columns found.")
            exit(1)
            
        print(f"[DO] Feature columns: {list(numeric_cols)}")
        data_numeric = df[numeric_cols].fillna(df[numeric_cols].mean())
        
        print("[DO] Applying Min-Max scaling to [1, 10]...")
        print("[DO] (Matches Liu PHE and Standard K-Means for fair comparison)")
        self.scaler = MinMaxScaler_1_10()
        scaled_data = self.scaler.fit_transform(data_numeric)
        
        print(f"[DO] Scaled range: [{scaled_data.min():.3f}, {scaled_data.max():.3f}]")
        print(f"[DO] ✅ All features now in [1, 10] range")
        
        return scaled_data.tolist(), list(numeric_cols)

    def _get_initial_centroids(self):
        print("[DO] K-Means++ initialization...")
        kmeans_init = KMeans(n_clusters=self.k, init='k-means++', n_init=1, max_iter=1)
        kmeans_init.fit(self.data)
        return kmeans_init.cluster_centers_.tolist()

    def _setup_encryption_optimized(self):
        """OPTIMIZED CKKS parameters for lower noise"""
        print("[DO] CKKS setup with OPTIMIZED parameters...")
        print("[DO] Optimizations:")
        print("[DO]   1. poly_modulus_degree: 16384 (very high precision)")
        print("[DO]   2. coeff_mod_bit_sizes: [60,50,50,50,50,60] (more depth)")
        print("[DO]   3. global_scale: 2^50 (higher precision)")
        print("[DO]   4. Manhattan distance (NO SQUARING - less noise!)")
        print("[DO]   5. MinMax [1, 10] scaling (matches Liu PHE)")
        print("[DO]   6. Inverse transform (centroids in original units)")
        print("[DO]   7. CHUNKED transmission (prevents memory exhaustion)")
        
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS, 
            poly_modulus_degree=16384,
            coeff_mod_bit_sizes=[60, 50, 50, 50, 50, 60]
        )
        self.context.generate_galois_keys()
        self.context.generate_relin_keys()
        self.context.global_scale = 2**50
        
        self.secret_key = self.context.secret_key()
        self.public_context = self.context.copy()
        self.public_context.make_context_public()
        print("[DO] ✓ Encryption ready (OPTIMIZED for low noise)")

    def _encrypt_data(self):
        print(f"[DO] Encrypting {len(self.data)} points...")
        start = time.time()
        encrypted_data = [ts.ckks_vector(self.context, point) for point in self.data]
        print(f"[DO] Encryption time: {time.time()-start:.2f}s")
        return encrypted_data

    def _inverse_transform_centroids(self, scaled_centroids):
        """Convert centroids from [1, 10] scaled space back to original units"""
        if self.scaler is None:
            print("[DO] WARNING: No scaler found, returning scaled centroids")
            return scaled_centroids
        
        centroid_array = np.array(scaled_centroids)
        original_centroids = self.scaler.inverse_transform(centroid_array)
        return original_centroids.tolist()

    def start_server(self, output_file='ckks_secure_results.csv'):
        encrypted_data = self._encrypt_data()
        self.performance_monitor.start_monitoring()
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((HOST, PORT))
            s.listen()
            print(f"\n[DO] Listening: {HOST}:{PORT}")
            conn, addr = s.accept()
            with conn:
                print(f"[DO] Connected: {addr}")
                
                # Send context
                start = time.time()
                send_msg(conn, self.public_context.serialize())
                self.performance_monitor.record_rtt('send_context', time.time()-start)
                
                # 🔥 CHUNKED DATA TRANSMISSION
                print(f"\n{'='*60}")
                print("CHUNKED DATA TRANSMISSION")
                print(f"{'='*60}")
                print(f"[DO] Serializing {len(encrypted_data)} encrypted points...")
                serialized_data = [enc_point.serialize() for enc_point in encrypted_data]
                print(f"[DO] ✓ Serialization complete")
                
                chunk_size = 50  # 50 points per chunk
                num_chunks = (len(serialized_data) + chunk_size - 1) // chunk_size
                print(f"[DO] Splitting into {num_chunks} chunks (size={chunk_size})...")
                
                start = time.time()
                
                # Send metadata
                metadata = {'total': len(serialized_data), 'chunks': num_chunks}
                send_msg(conn, metadata)
                print(f"[DO] ✓ Metadata sent")
                
                # Send chunks with progress
                for i in range(0, len(serialized_data), chunk_size):
                    chunk = serialized_data[i:i+chunk_size]
                    send_msg(conn, chunk)
                    chunk_num = i//chunk_size + 1
                    if chunk_num % 10 == 0 or chunk_num == num_chunks:
                        print(f"[DO] Sent chunk {chunk_num}/{num_chunks} ({chunk_num/num_chunks*100:.1f}%)")
                
                transmission_time = time.time() - start
                print(f"[DO] ✓ All data transmitted in {transmission_time:.2f}s")
                print(f"{'='*60}\n")
                self.performance_monitor.record_rtt('send_data', transmission_time)
                
                # Send centroids
                start = time.time()
                send_msg(conn, self.initial_centroids)
                self.performance_monitor.record_rtt('send_centroids', time.time()-start)

                print("\n[DO] Oracle mode active (MANHATTAN distance)\n")
                decryption_count = 0
                iteration = 0
                final_centroids, final_assignments = None, None
                
                while True:
                    req_type = recv_msg(conn)
                    if req_type is None:
                        break
                    
                    iter_start = time.time()
                    
                    if req_type == 'DECRYPT_DIST_MANHATTAN':
                        enc_dist = recv_msg(conn)
                        if enc_dist is None:
                            break
                        
                        enc_value = ts.ckks_vector_from(self.context, enc_dist)
                        decrypted_diffs = enc_value.decrypt(self.secret_key)
                        manhattan_dist = sum(abs(d) for d in decrypted_diffs[:len(self.numeric_columns)])
                        
                        send_msg(conn, manhattan_dist)
                        decryption_count += 1
                        
                    elif req_type == 'ITERATION_COMPLETE':
                        iteration += 1
                        iter_time = time.time() - iter_start
                        self.performance_monitor.record_iteration_time(iteration, iter_time)
                        print(f"[DO] Iter {iteration}: {decryption_count} Manhattan decrypts, {iter_time:.3f}s")
                        decryption_count = 0
                        send_msg(conn, 'ACK')
                        
                    elif req_type == 'CONVERGED':
                        print(f"\n[DO] Converged in {iteration} iterations")
                        send_msg(conn, 'ACK')
                        
                    elif req_type == 'FINAL_ENCRYPTED_RESULTS':
                        print(f"\n{'='*60}")
                        print("[DO] RECEIVING ENCRYPTED RESULTS FROM 3RD PARTY")
                        print(f"{'='*60}\n")
                        
                        print("[DO] Receiving encrypted centroids...")
                        num = recv_msg(conn)
                        final_centroids = []
                        
                        for i in range(num):
                            enc_c = ts.ckks_vector_from(self.context, recv_msg(conn))
                            decrypted = enc_c.decrypt(self.secret_key)[:len(self.numeric_columns)]
                            final_centroids.append(decrypted)
                        
                        print(f"[DO] ✓ Decrypted {num} centroids")
                        
                        print("[DO] Receiving assignments...")
                        final_assignments = recv_msg(conn)
                        print(f"[DO] ✓ Received {len(final_assignments)} assignments")
                        
                        send_msg(conn, 'RESULTS_SAVED')
                        break
                    
                    elif req_type == 'SHUTDOWN':
                        break
                
                self.performance_monitor.stop_monitoring()
                perf_stats = self.performance_monitor.get_statistics()
                
                print(f"\n{'='*60}")
                print("DECRYPTED RESULTS ([1, 10] SCALED SPACE)")
                print(f"{'='*60}\n")
                
                if final_centroids:
                    print("Final centroids ([1, 10] scaled units):")
                    for i, centroid in enumerate(final_centroids):
                        print(f"  Cluster {i}: {[f'{x:.3f}' for x in centroid]}")
                
                if final_centroids:
                    original_centroids = self._inverse_transform_centroids(final_centroids)
                    
                    print(f"\n{'='*60}")
                    print("CENTROIDS IN ORIGINAL UNITS")
                    print(f"{'='*60}")
                    for i, centroid in enumerate(original_centroids):
                        print(f"\nCluster {i}:")
                        for feature, value in zip(self.numeric_columns, centroid):
                            print(f"  {feature}: {value:.3f}")
                    print(f"{'='*60}\n")
                
                print(f"\n{'='*60}")
                print("PERFORMANCE SUMMARY")
                print(f"{'='*60}")
                print(f"Runtime: {perf_stats['total_runtime']:.2f}s")
                print(f"Iterations: {perf_stats['total_iterations']}")
                print(f"CPU - Avg: {perf_stats['cpu_stats']['avg_cpu']:.1f}%")
                print(f"RTT - Avg: {perf_stats['rtt_stats']['avg_rtt']*1000:.1f}ms")
                print(f"{'='*60}\n")
                
                if final_centroids and final_assignments:
                    self._save_results(final_centroids, final_assignments, perf_stats, output_file)

    def _save_results(self, final_centroids, final_assignments, perf_stats, output_file):
        try:
            original_centroids = self._inverse_transform_centroids(final_centroids)
            
            results_df = self.original_data.copy()
            results_df['Cluster'] = final_assignments
            
            if self.has_labels:
                results_df['True_Label'] = self.true_labels
            
            results_df.to_csv(output_file, index=False)
            print(f"[DO] Results saved: {output_file}")
            
            centroids_df = pd.DataFrame(original_centroids, columns=self.numeric_columns)
            centroids_filename = output_file.replace('.csv', '_centroids.csv')
            centroids_df.to_csv(centroids_filename, index=False)
            print(f"[DO] Centroids (original units) saved: {centroids_filename}")
            
            scaled_centroids_df = pd.DataFrame(final_centroids, columns=self.numeric_columns)
            scaled_centroids_filename = output_file.replace('.csv', '_centroids_1_10.csv')
            scaled_centroids_df.to_csv(scaled_centroids_filename, index=False)
            print(f"[DO] Centroids ([1, 10] scaled) saved: {scaled_centroids_filename}")
            
            pd.DataFrame([perf_stats]).to_csv(output_file.replace('.csv', '_performance.csv'), index=False)
            
            if self.performance_monitor.rtt_measurements:
                pd.DataFrame(self.performance_monitor.rtt_measurements).to_csv(
                    output_file.replace('.csv', '_rtt.csv'), index=False)
            if self.performance_monitor.iteration_times:
                pd.DataFrame(self.performance_monitor.iteration_times).to_csv(
                    output_file.replace('.csv', '_iterations.csv'), index=False)
            
            if self.has_labels:
                print(f"\n{'='*80}")
                print(f"OPTIONAL QUALITY METRICS (Labels detected)")
                print(f"{'='*80}")
                
                predicted_labels = np.array(final_assignments)
                
                metrics = print_clustering_metrics(
                    self.true_labels, 
                    predicted_labels, 
                    f"CKKS  - {self.label_column.upper() if self.label_column else 'DATASET'}"
                )
                
                metrics_df = pd.DataFrame([metrics])
                metrics_filename = output_file.replace('.csv', '_metrics.csv')
                metrics_df.to_csv(metrics_filename, index=False)
                print(f"[INFO] Metrics saved to {metrics_filename}")
                
                comparison_plot_path = output_file.replace('.csv', '_comparison.png')
                
                plot_comparison(
                    self.original_data[self.numeric_columns],
                    self.true_labels,
                    predicted_labels,
                    original_centroids,
                    self.numeric_columns,
                    f"CKKS  - {self.label_column.upper() if self.label_column else 'DATASET'}",
                    comparison_plot_path
                )
            
            print("[DO] Creating visualization...")
            plot_clusters(
                self.original_data[self.numeric_columns],
                np.array(final_assignments),
                original_centroids,
                perf_stats['total_iterations'],
                self.numeric_columns,
                output_file.replace('.csv', '_plot.png')
            )
            
            print(f"\n{'='*60}")
            print("CLUSTER DISTRIBUTION")
            print(f"{'='*60}")
            unique, counts = np.unique(final_assignments, return_counts=True)
            for c, n in zip(unique, counts):
                print(f"Cluster {c}: {n} points ({n/len(final_assignments)*100:.1f}%)")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"[DO] Save error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    CSV_PATH = '../dataset/dataset_original.csv'
    K_CLUSTERS = 5
    OUTPUT = 'ckks_minmax_4618_chunked.csv'
    
    print(f"\n{'='*80}")
    print("SECURE CKKS K-MEANS")
    print("=" * 80)

    
    try:
        owner = SecureDataOwner(CSV_PATH, K_CLUSTERS)
        owner.start_server(OUTPUT)
        print("[DO] Shutdown complete.")
    except Exception as e:
        print(f"[DO] Error: {e}")
        import traceback
        traceback.print_exc()