# DO_bgv_encrypted_sums.py - BGV Data Owner with Encrypted Sums Protocol
# SEAL-Python Implementation with MinMax [1, 10] Scaling

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, 
                            v_measure_score, homogeneity_score, completeness_score)
import socket
import pickle
import time
import psutil
import threading
import matplotlib.pyplot as plt
import os
import gc

# SEAL-Python import
import seal

# Local imports
from preprocessing_minmax import (
    preprocess_for_bgv, postprocess_from_bgv,
    save_scaler, load_scaler
)
from comm_utils import send_msg, recv_msg, HOST, PORT


class MinMaxScaler_1_10:
    """Custom scaler for [1, 10] range"""
    def __init__(self):
        self.scaler = MinMaxScaler()
    
    def fit(self, X):
        self.scaler.fit(X)
        return self
    
    def transform(self, X):
        scaled_01 = self.scaler.transform(X)
        return scaled_01 * 9 + 1
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X):
        scaled_01 = (X - 1) / 9
        return self.scaler.inverse_transform(scaled_01)


class PerformanceMonitor:
    """Monitor performance metrics"""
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
    """Print clustering validation metrics"""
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
        print(f"✅ EXCELLENT - BGV encryption working perfectly!")
    elif avg_score > 0.5:
        print(f"✓ GOOD - Acceptable performance")
    else:
        print(f"⚠ MODERATE - May need more tuning")
    print("=" * 80 + "\n")
    
    return {
        'ari': ari, 'nmi': nmi, 'v_measure': v_measure,
        'homogeneity': homogeneity, 'completeness': completeness,
        'purity': purity, 'avg_score': avg_score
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
        ax2.set_title(f'PREDICTED', fontsize=14, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('Secure K Means: BGV Encrypted Sums', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[DO] Comparison plot saved: {save_path}")
        
        plt.close()
        
    except Exception as e:
        print(f"[DO] Comparison plot error: {e}")


def plot_clusters(data, labels, centroids, iteration, attribute_names, save_path=None):
    """Plot cluster visualization"""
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
        plt.title(f'Secure K-Means: BGV Encrypted Sums', fontsize=16, fontweight='bold')
        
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
        
        stats_text = f'BGV Encrypted Sums - Clusters: {len(unique_labels)}, Points: {len(data_2d)}'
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


class SecureBGVDataOwner:
    """BGV Data Owner with Encrypted Sums Protocol (Oracle Role)"""
    def __init__(self, csv_path, k, scaling_factor=10**4):
        self.k = k
        self.scaling_factor = scaling_factor
        self.scaler = None
        self.scaler_path = 'scaler_1_10.pkl'
        
        self.data, self.numeric_columns = self._load_data(csv_path)
        
        # Keep [1, 10] scaled data (not used in this protocol, but kept for consistency)
        self.temp_scaler = MinMaxScaler_1_10()
        self.data_1_10 = self.temp_scaler.fit_transform(self.data)
        
        # Label detection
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
                    print(f"\n[INFO] Found label column: '{col}'")
                    print(f"[INFO] Label mapping: {label_map}")
                else:
                    self.true_labels = labels.values
                    print(f"\n[INFO] Found numeric label column: '{col}'")
                
                print(f"[INFO] Classes: {np.unique(self.true_labels)}")
                break
        
        if not self.has_labels:
            print("\n[CLUSTERING MODE] No label column - unsupervised clustering")
        
        # BGV components
        self.context = None
        self.secret_key = None
        self.public_key = None
        self.relin_keys = None
        self.encryptor = None
        self.decryptor = None
        self.evaluator = None
        self.encoder = None
        self.slot_count = 0
        self.plain_modulus = 0
        
        self.initial_centroids = self._get_initial_centroids()
        self._setup_bgv_encryption()
        self.performance_monitor = PerformanceMonitor()

    def _load_data(self, csv_path):
        """Load data"""
        print(f"[DO] Loading: {csv_path}")
        try:
            df = pd.read_csv(csv_path)
            self.original_data = df.copy()
        except FileNotFoundError:
            print(f"[DO] ERROR: Dataset not found: {csv_path}")
            exit(1)
        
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
        
        print(f"[DO] Raw data range: [{data_numeric.values.min():.3f}, {data_numeric.values.max():.3f}]")
        
        return data_numeric.values, list(numeric_cols)

    def _get_initial_centroids(self):
        """K-means++ initialization"""
        print("[DO] K-Means++ initialization (on [1,10] scaled data)...")
        
        temp_scaler = MinMaxScaler_1_10()
        temp_scaled = temp_scaler.fit_transform(self.data)
        
        kmeans_init = KMeans(n_clusters=self.k, init='k-means++', n_init=1, max_iter=1, random_state=42)
        kmeans_init.fit(temp_scaled)
        
        print(f"[DO] Initial centroids computed (k={self.k})")
        
        return kmeans_init.cluster_centers_

    def _setup_bgv_encryption(self):
        """Setup BGV encryption"""
        print("\n" + "="*80)
        print("[DO] BGV ENCRYPTION SETUP")
        print("="*80)
        
        poly_modulus_degree = 8192
        plain_modulus = seal.PlainModulus.Batching(poly_modulus_degree, 24)
        plain_modulus_value = plain_modulus.value()
        # plain_modulus_value = 10485761
        
        print(f"[DO] Polynomial modulus degree: {poly_modulus_degree}")
        print(f"[DO] Plaintext modulus: {plain_modulus_value:,}")
        print(f"[DO] Scaling factor: {self.scaling_factor:,}")
        print(f"[DO] Preprocessing: MinMax [1, 10] (Stage 1)")
        
        parms = seal.EncryptionParameters(seal.scheme_type.bgv)
        parms.set_poly_modulus_degree(poly_modulus_degree)
        parms.set_coeff_modulus(seal.CoeffModulus.BFVDefault(poly_modulus_degree))
        parms.set_plain_modulus(plain_modulus_value)
        
        self.context = seal.SEALContext(parms)
        
        print(f"[DO] Context created successfully")
        
        keygen = seal.KeyGenerator(self.context)
        self.secret_key = keygen.secret_key()
        self.public_key = keygen.create_public_key()
        self.relin_keys = keygen.create_relin_keys()
        
        self.encryptor = seal.Encryptor(self.context, self.public_key)
        self.decryptor = seal.Decryptor(self.context, self.secret_key)
        self.evaluator = seal.Evaluator(self.context)
        self.encoder = seal.BatchEncoder(self.context)
        
        self.slot_count = self.encoder.slot_count()
        self.plain_modulus = plain_modulus_value
        
        print(f"[DO] Batch encoder slot count: {self.slot_count}")
        print("[DO] ✓ BGV encryption ready")
        print("="*80 + "\n")

    def _encrypt_data(self):
        """Encrypt data"""
        print("\n" + "="*80)
        print("[DO] TWO-STAGE PREPROCESSING (MinMax [1, 10])")
        print("="*80)
        
        scaled_integers, self.scaler = preprocess_for_bgv(
            data=self.data,
            scaler=None,
            scaling_factor=self.scaling_factor,
            fit_scaler=True,
            plaintext_modulus=self.plain_modulus,
            verbose=True
        )
        
        save_scaler(self.scaler, self.scaler_path)
        print(f"[DO] ✓ Scaler saved: {self.scaler_path}")
        
        print(f"\n{'='*80}")
        print("[DO] ENCRYPTING PREPROCESSED DATA")
        print(f"{'='*80}")
        print(f"[DO] Encrypting {len(scaled_integers)} points with BGV...")
        
        start = time.time()
        encrypted_data = []
        
        for i, point in enumerate(scaled_integers):
            encrypted_point = []
            
            for feature_val in point:
                int_vec = [int(feature_val)] + [0] * (self.slot_count - 1)
                plain = self.encoder.encode(int_vec)
                cipher = self.encryptor.encrypt(plain)
                encrypted_point.append(cipher)
            
            encrypted_data.append(encrypted_point)
            
            if (i + 1) % 50 == 0:
                print(f"[DO] Encrypted {i+1}/{len(scaled_integers)} points...")
        
        elapsed = time.time() - start
        print(f"[DO] Encryption time: {elapsed:.2f}s ({elapsed/len(scaled_integers)*1000:.1f}ms per point)")
        print(f"{'='*80}\n")
        
        return encrypted_data

    def _to_signed_int(self, unsigned_value):
        """Convert unsigned to signed integer"""
        threshold = self.plain_modulus // 2
        
        if unsigned_value > threshold:
            return unsigned_value - self.plain_modulus
        else:
            return unsigned_value
    
    def _decrypt_manhattan_distance(self, encrypted_diff):
        """Decrypt difference vector and compute Manhattan distance"""
        try:
            decrypted_values = []
            
            for cipher in encrypted_diff:
                plain = self.decryptor.decrypt(cipher)
                decoded = self.encoder.decode(plain)
                unsigned_val = decoded[0] if len(decoded) > 0 else 0
                signed_val = self._to_signed_int(unsigned_val)
                decrypted_values.append(signed_val)
            
            manhattan_dist = sum(abs(v) for v in decrypted_values)
            
            return manhattan_dist
            
        except Exception as e:
            print(f"[DO] Decryption error: {e}")
            return None

    def start_server(self, output_file='bgv_encrypted_sums_results.csv'):
        """Main server loop - ORACLE ROLE for distance & centroid computation"""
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
                
                try:
                    # Send parameters
                    print("[DO] Sending parameters...")
                    start = time.time()
                    params_data = {
                        'poly_modulus_degree': 8192,
                        'plain_modulus': self.plain_modulus,
                        'coeff_modulus_bits': [20] * 5,
                        'scaling_factor': self.scaling_factor,
                        'n_features': len(self.numeric_columns)
                    }
                    send_msg(conn, params_data)
                    self.performance_monitor.record_rtt('send_params', time.time()-start)
                    print("[DO] ✓ Parameters sent")
                    
                    # Send keys
                    print("[DO] Sending keys...")
                    start = time.time()
                    
                    self.public_key.save('temp_public_key.seal')
                    self.relin_keys.save('temp_relin_keys.seal')
                    
                    with open('temp_public_key.seal', 'rb') as f:
                        public_key_bytes = f.read()
                    with open('temp_relin_keys.seal', 'rb') as f:
                        relin_keys_bytes = f.read()
                    
                    print(f"[DO] Public key size: {len(public_key_bytes):,} bytes")
                    print(f"[DO] Relin keys size: {len(relin_keys_bytes):,} bytes")
                    
                    send_msg(conn, public_key_bytes)
                    print("[DO] ✓ Public key sent")
                    
                    send_msg(conn, relin_keys_bytes)
                    print("[DO] ✓ Relin keys sent")
                    
                    os.remove('temp_public_key.seal')
                    os.remove('temp_relin_keys.seal')
                    
                    self.performance_monitor.record_rtt('send_keys', time.time()-start)
                    
                    # MEMORY-EFFICIENT STREAMING TRANSMISSION
                    print("\n" + "="*80)
                    print("[DO] MEMORY-EFFICIENT STREAMING TRANSMISSION")
                    print("="*80)
                    print(f"[DO] Total points: {len(encrypted_data)}")
                    print(f"[DO] Strategy: Serialize → Send → Free (streaming)")
                    
                    chunk_size = 5
                    num_chunks = (len(encrypted_data) + chunk_size - 1) // chunk_size
                    
                    print(f"[DO] Chunk size: {chunk_size} points")
                    print(f"[DO] Total chunks: {num_chunks}")
                    
                    metadata = {
                        'total': len(encrypted_data),
                        'chunks': num_chunks,
                        'chunk_size': chunk_size
                    }
                    send_msg(conn, metadata)
                    print(f"[DO] ✓ Metadata sent")
                    
                    start = time.time()
                    total_bytes_sent = 0
                    last_gb_milestone = 0
                    
                    for chunk_idx in range(num_chunks):
                        start_idx = chunk_idx * chunk_size
                        end_idx = min(start_idx + chunk_size, len(encrypted_data))
                        
                        chunk_serialized = []
                        chunk_bytes = 0
                        
                        for i in range(start_idx, end_idx):
                            point = encrypted_data[i]
                            serialized_point = []
                            
                            for j, cipher in enumerate(point):
                                temp_name = f'temp_cipher_{i}_{j}.seal'
                                cipher.save(temp_name)
                                
                                with open(temp_name, 'rb') as f:
                                    cipher_bytes = f.read()
                                
                                serialized_point.append(cipher_bytes)
                                chunk_bytes += len(cipher_bytes)
                                os.remove(temp_name)
                            
                            chunk_serialized.append(serialized_point)
                        
                        send_msg(conn, chunk_serialized)
                        total_bytes_sent += chunk_bytes
                        
                        del chunk_serialized
                        
                        chunk_num = chunk_idx + 1
                        
                        current_gb = total_bytes_sent / 1_000_000_000
                        if int(current_gb) > last_gb_milestone:
                            last_gb_milestone = int(current_gb)
                            print(f"[DO] 📊 {last_gb_milestone} GB transmitted")
                        
                        if chunk_num % 10 == 0 or chunk_num == num_chunks:
                            elapsed = time.time() - start
                            rate = chunk_num / elapsed if elapsed > 0 else 0
                            eta = (num_chunks - chunk_num) / rate if rate > 0 else 0
                            
                            process = psutil.Process()
                            mem_gb = process.memory_info().rss / 1024**3
                            mb_sent = total_bytes_sent / 1_000_000
                            
                            print(f"[DO] Chunk {chunk_num}/{num_chunks} ({chunk_num/num_chunks*100:.1f}%) | "
                                  f"Sent: {mb_sent:.0f} MB | RAM: {mem_gb:.1f} GB | ETA: {eta:.0f}s")
                        
                        if chunk_num % 20 == 0:
                            gc.collect()
                    
                    del encrypted_data
                    gc.collect()
                    
                    transmission_time = time.time() - start
                    final_mb = total_bytes_sent / 1_000_000
                    
                    print(f"\n[DO] ✓ All data transmitted!")
                    print(f"[DO] Total sent: {final_mb:.1f} MB ({total_bytes_sent / 1_000_000_000:.2f} GB)")
                    print(f"[DO] Transmission time: {transmission_time:.2f}s")
                    print(f"[DO] Average speed: {final_mb/transmission_time:.1f} MB/s")
                    
                    process = psutil.Process()
                    final_mem_gb = process.memory_info().rss / 1024**3
                    print(f"[DO] Final RAM usage: {final_mem_gb:.1f} GB")
                    print("="*80 + "\n")
                    
                    self.performance_monitor.record_rtt('send_data', transmission_time)
                    
                    # Send initial centroids (scaled integers)
                    print("[DO] Sending initial centroids...")
                    start = time.time()
                    scaled_centroids = np.round(self.initial_centroids * self.scaling_factor).astype(np.int64)
                    send_msg(conn, scaled_centroids.tolist())
                    self.performance_monitor.record_rtt('send_centroids', time.time()-start)
                    print("[DO] ✓ Initial centroids sent")

                    print("\n[DO] Oracle mode active (Distance decryption & Centroid computation)\n")
                    print("[DO] Protocol: Encrypted Sums")
                    print("[DO] DO does NOT learn assignments")
                    print("[DO] TP checks convergence\n")
                    
                    decryption_count = 0
                    centroid_computations = 0
                    iteration = 0
                    final_centroids, final_assignments = None, None
                    
                    while True:
                        req_type = recv_msg(conn)
                        if req_type is None:
                            break
                        
                        if req_type == 'DECRYPT_DIST_MANHATTAN':
                            # Distance decryption oracle
                            serialized_diff = recv_msg(conn)
                            if serialized_diff is None:
                                break
                            
                            encrypted_diff = []
                            for idx, cipher_bytes in enumerate(serialized_diff):
                                temp_name = f'temp_diff_{idx}.seal'
                                
                                with open(temp_name, 'wb') as f:
                                    f.write(cipher_bytes)
                                
                                cipher = seal.Ciphertext()
                                cipher.load(self.context, temp_name)
                                encrypted_diff.append(cipher)
                                
                                os.remove(temp_name)
                            
                            manhattan_dist = self._decrypt_manhattan_distance(encrypted_diff)
                            
                            send_msg(conn, manhattan_dist)
                            decryption_count += 1
                        
                        # 🔥 ENCRYPTED SUMS PROTOCOL
                        elif req_type == 'UPDATE_CENTROIDS_ENCRYPTED':
                            centroid_start = time.time()
                            
                            print(f"[DO] Receiving encrypted cluster sums from TP...")
                            
                            # Receive cluster sizes (plaintext)
                            cluster_sizes = recv_msg(conn)
                            if cluster_sizes is None:
                                break
                            
                            print(f"[DO] Cluster sizes: {cluster_sizes}")
                            
                            # Receive encrypted sums for each cluster
                            encrypted_centroids = []
                            
                            for cluster_id in range(self.k):
                                serialized_sum = recv_msg(conn)
                                if serialized_sum is None:
                                    break
                                
                                # Decrypt cluster sum
                                decrypted_sum = []
                                for idx, cipher_bytes in enumerate(serialized_sum):
                                    temp_name = f'temp_sum_{cluster_id}_{idx}.seal'
                                    
                                    with open(temp_name, 'wb') as f:
                                        f.write(cipher_bytes)
                                    
                                    cipher = seal.Ciphertext()
                                    cipher.load(self.context, temp_name)
                                    
                                    plain = self.decryptor.decrypt(cipher)
                                    decoded = self.encoder.decode(plain)
                                    unsigned_val = decoded[0] if len(decoded) > 0 else 0
                                    signed_val = self._to_signed_int(unsigned_val)
                                    decrypted_sum.append(signed_val)
                                    
                                    os.remove(temp_name)
                                
                                # Compute centroid = sum / size (PLAINTEXT DIVISION)
                                cluster_size = cluster_sizes[cluster_id]
                                
                                if cluster_size > 0:
                                    centroid = [s / cluster_size for s in decrypted_sum]
                                else:
                                    print(f"[DO] WARNING: Cluster {cluster_id} is empty, using zeros")
                                    centroid = [0] * len(decrypted_sum)
                                
                                # Encrypt centroid
                                encrypted_centroid = []
                                for feature_val in centroid:
                                    int_val = int(round(feature_val))
                                    int_vec = [int_val] + [0] * (self.slot_count - 1)
                                    plain = self.encoder.encode(int_vec)
                                    cipher = self.encryptor.encrypt(plain)
                                    encrypted_centroid.append(cipher)
                                
                                encrypted_centroids.append(encrypted_centroid)
                            
                            # Send encrypted centroids back to TP
                            print(f"[DO] Sending {len(encrypted_centroids)} encrypted centroids to TP...")
                            for encrypted_centroid in encrypted_centroids:
                                serialized_centroid = []
                                for idx, cipher in enumerate(encrypted_centroid):
                                    temp_name = f'temp_send_centroid_{idx}.seal'
                                    cipher.save(temp_name)
                                    
                                    with open(temp_name, 'rb') as f:
                                        cipher_bytes = f.read()
                                    
                                    serialized_centroid.append(cipher_bytes)
                                    os.remove(temp_name)
                                
                                send_msg(conn, serialized_centroid)
                            
                            centroid_time = time.time() - centroid_start
                            centroid_computations += 1
                            
                            print(f"[DO] ✓ Sent encrypted centroids to TP ({centroid_time:.3f}s)")
                            self.performance_monitor.record_rtt('centroid_computation', centroid_time)
                            
                        elif req_type == 'ITERATION_COMPLETE':
                            iteration += 1
                            print(f"[DO] Iter {iteration}: {decryption_count} distance decrypts, "
                                  f"{centroid_computations} centroid computations")
                            decryption_count = 0
                            centroid_computations = 0
                            send_msg(conn, 'ACK')
                            
                        elif req_type == 'CONVERGED':
                            print(f"\n[DO] ✓ TP reports convergence after {iteration} iterations")
                            send_msg(conn, 'ACK')
                            
                        elif req_type == 'FINAL_ENCRYPTED_RESULTS':
                            print(f"\n{'='*60}")
                            print("[DO] RECEIVING ENCRYPTED RESULTS FROM TP")
                            print(f"{'='*60}\n")
                            
                            num_centroids = recv_msg(conn)
                            final_centroids_scaled = []
                            
                            for i in range(num_centroids):
                                serialized_centroid = recv_msg(conn)
                                centroid_values = []
                                
                                for idx, cipher_bytes in enumerate(serialized_centroid):
                                    temp_name = f'temp_result_{i}_{idx}.seal'
                                    
                                    with open(temp_name, 'wb') as f:
                                        f.write(cipher_bytes)
                                    
                                    cipher = seal.Ciphertext()
                                    cipher.load(self.context, temp_name)
                                    
                                    plain = self.decryptor.decrypt(cipher)
                                    decoded = self.encoder.decode(plain)
                                    unsigned_val = decoded[0] if len(decoded) > 0 else 0
                                    signed_val = self._to_signed_int(unsigned_val)
                                    centroid_values.append(signed_val)
                                    
                                    os.remove(temp_name)
                                
                                final_centroids_scaled.append(centroid_values)
                            
                            print(f"[DO] ✓ Decrypted {num_centroids} centroids")
                            
                            final_assignments = recv_msg(conn)
                            print(f"[DO] ✓ Received {len(final_assignments)} assignments")
                            
                            send_msg(conn, 'RESULTS_SAVED')
                            break
                        
                        elif req_type == 'SHUTDOWN':
                            break
                    
                    self.performance_monitor.stop_monitoring()
                    perf_stats = self.performance_monitor.get_statistics()
                    
                    # Postprocess results
                    if final_centroids_scaled:
                        print(f"\n{'='*60}")
                        print("DECRYPTED RESULTS (SCALED INTEGERS)")
                        print(f"{'='*60}\n")
                        
                        print("Final centroids (scaled integers):")
                        for i, centroid in enumerate(final_centroids_scaled):
                            print(f"  Cluster {i}: {centroid}")
                        
                        print(f"\n{'='*60}")
                        print("POSTPROCESSING: Reversing Two-Stage Scaling")
                        print(f"{'='*60}")
                        
                        scaler = load_scaler(self.scaler_path)
                        
                        original_centroids = postprocess_from_bgv(
                            np.array(final_centroids_scaled),
                            scaler,
                            scaling_factor=self.scaling_factor,
                            verbose=True
                        )
                        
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
                    print(f"Runtime: {perf_stats['total_runtime']:.2f}s ({perf_stats['total_runtime']/60:.1f} min)")
                    print(f"Iterations: {perf_stats['total_iterations']}")
                    print(f"CPU - Avg: {perf_stats['cpu_stats']['avg_cpu']:.1f}%")
                    print(f"RTT - Avg: {perf_stats['rtt_stats']['avg_rtt']*1000:.1f}ms")
                    print(f"{'='*60}\n")
                    
                    if final_centroids_scaled and final_assignments:
                        self._save_results(final_centroids_scaled, final_assignments, 
                                         perf_stats, output_file)
                
                except BrokenPipeError:
                    print(f"\n[DO] ERROR: Connection lost - Third Party disconnected")
                except Exception as e:
                    print(f"\n[DO] ERROR: {e}")
                    import traceback
                    traceback.print_exc()

    def _save_results(self, final_centroids_scaled, final_assignments, perf_stats, output_file):
        """Save results"""
        try:
            scaler = load_scaler(self.scaler_path)
            original_centroids = postprocess_from_bgv(
                np.array(final_centroids_scaled),
                scaler,
                scaling_factor=self.scaling_factor,
                verbose=False
            )
            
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
            
            unscaled_centroids = np.array(final_centroids_scaled) / self.scaling_factor
            scaled_centroids_df = pd.DataFrame(unscaled_centroids, columns=self.numeric_columns)
            scaled_centroids_filename = output_file.replace('.csv', '_centroids_1_10.csv')
            scaled_centroids_df.to_csv(scaled_centroids_filename, index=False)
            print(f"[DO] Centroids ([1, 10] scaled) saved: {scaled_centroids_filename}")
            
            pd.DataFrame([perf_stats]).to_csv(
                output_file.replace('.csv', '_performance.csv'), index=False)
            
            if self.has_labels:
                print(f"\n{'='*80}")
                print(f"CLUSTERING QUALITY METRICS")
                print(f"{'='*80}")
                
                metrics = print_clustering_metrics(
                    self.true_labels, 
                    np.array(final_assignments), 
                    f"BGV Encrypted Sums - {self.label_column.upper() if self.label_column else 'DATASET'}"
                )
                
                pd.DataFrame([metrics]).to_csv(
                    output_file.replace('.csv', '_metrics.csv'), index=False)
                
                plot_comparison(
                    self.original_data[self.numeric_columns],
                    self.true_labels,
                    np.array(final_assignments),
                    original_centroids,
                    self.numeric_columns,
                    f"BGV Encrypted Sums - {self.label_column.upper() if self.label_column else 'DATASET'}",
                    output_file.replace('.csv', '_comparison.png')
                )
            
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
    CSV_PATH = 'dataset_original.csv'
    K_CLUSTERS = 3
    OUTPUT = 'bgv_results_24.csv'
    SCALING_FACTOR = 10**4
    
    print(f"\n{'='*80}")
    print("BGV FHE SECURE K-MEANS - ENCRYPTED SUMS PROTOCOL")
    print("Data Owner: Oracle for distance & centroid computation")
    print("Third Party: Assigns clusters, computes sums, checks convergence")
    print("=" * 80)
     
    try:
        owner = SecureBGVDataOwner(CSV_PATH, K_CLUSTERS, SCALING_FACTOR)
        owner.start_server(OUTPUT)
        print("[DO] BGV shutdown complete.")
    except Exception as e:
        print(f"[DO] Error: {e}")
        import traceback
        traceback.print_exc()