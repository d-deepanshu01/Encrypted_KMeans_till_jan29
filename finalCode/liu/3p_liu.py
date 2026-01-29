import socket
import json
import numpy as np
import random
import pandas as pd
from typing import List, Dict, Any, Tuple
import sys
import time
import psutil
import threading
from datetime import datetime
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

def kmeans_plus_plus_init(encrypted_dataset: np.ndarray, k: int, seed: int = 42) -> List[int]:
    """
    K-means++ initialization (approximation with encrypted data)
    
    Args:
        encrypted_dataset: (n, d, m) array
        k: number of clusters
        seed: random seed
    Returns: List of k initial centroid indices
    """
    np.random.seed(seed)
    n = len(encrypted_dataset)
    
    if k >= n:
        return list(range(n))
    
    # First centroid: random
    centroids = [np.random.randint(0, n)]
    
    # Remaining centroids: maximize distance in encrypted space
    for _ in range(1, k):
        max_min_dist = -1
        best_idx = -1
        
        for point_idx in range(n):
            if point_idx in centroids:
                continue
            
            min_dist = float('inf')
            for centroid_idx in centroids:
                # L2 distance in encrypted space
                dist = np.sum((encrypted_dataset[point_idx] - encrypted_dataset[centroid_idx])**2)
                min_dist = min(min_dist, dist)
            
            if min_dist > max_min_dist:
                max_min_dist = min_dist
                best_idx = point_idx
        
        if best_idx != -1:
            centroids.append(best_idx)
    
    print(f"[THIRD PARTY] K-means++ initialization: {centroids}")
    return centroids

def calculate_encrypted_distances_vectorized(
    encrypted_dataset: np.ndarray,
    encrypted_centroids: np.ndarray
) -> np.ndarray:
    """
    CORRECT: Calculate E(point - centroid) for all points and centroids
    NO UDM - direct computation
    
    Args:
        encrypted_dataset: (n, d, m) array of encrypted data points
        encrypted_centroids: (k, d, m) array of encrypted centroids (RE-ENCRYPTED means)
    Returns: (n, k, d, m) array of encrypted differences
    """
    n, d, m = encrypted_dataset.shape
    k = len(encrypted_centroids)
    
    # Pre-allocate result
    encrypted_distances = np.zeros((n, k, d, m))
    
    # For each centroid, compute distances to all points
    for cluster_id in range(k):
        # encrypted_dataset: (n, d, m)
        # encrypted_centroids[cluster_id]: (d, m)
        # Broadcasting: (n, d, m) - (d, m) = (n, d, m)
        encrypted_distances[:, cluster_id, :, :] = encrypted_dataset - encrypted_centroids[cluster_id]
    
    return encrypted_distances

def calculate_cluster_sums_vectorized(
    clusters: List[np.ndarray],
    encrypted_dataset: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized cluster sum calculation
    
    Args:
        clusters: List of k arrays, each containing member indices
        encrypted_dataset: (n, d, m) array
    Returns: 
        cluster_sums: (k, d, m) array
        cluster_sizes: (k,) array
    """
    k = len(clusters)
    _, d, m = encrypted_dataset.shape
    
    cluster_sums = np.zeros((k, d, m))
    cluster_sizes = np.zeros(k, dtype=int)
    
    for i, members in enumerate(clusters):
        if len(members) == 0:
            continue
        
        cluster_sizes[i] = len(members)
        # Vectorized sum across all members
        cluster_sums[i] = np.sum(encrypted_dataset[members], axis=0)
    
    return cluster_sums, cluster_sizes

class CorrectThirdParty:
    """
    MATHEMATICALLY CORRECT Third Party - NO UDM, NO SHIFT MATRICES
    
    Computes distances directly to re-encrypted centroids each iteration.
    This is the approach proven correct in the technical report.
    """
    def __init__(self):
        self.encrypted_dataset = None  # NO UDM!
        self.k = None
        self.num_records = None
        self.num_attributes = None
        self.client_socket = None
        self.attributes = None
        self.current_centroids = None  # Re-encrypted centroids
        self.current_cluster_assignments = None
        self.performance_monitor = PerformanceMonitor()

    def _send_json_compressed(self, sock, data):
        """Send compressed JSON/pickle data"""
        try:
            start_time = time.time()
            
            # Use pickle for NumPy arrays
            if any(isinstance(v, np.ndarray) for v in data.values()):
                message = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                message = json.dumps(data, default=str).encode('utf-8')
            
            # Compress for large data
            if len(message) > 10000:
                message = zlib.compress(message, level=6)
                compressed = True
            else:
                compressed = False
            
            # Send header
            header = len(message).to_bytes(4, 'big') + (1 if compressed else 0).to_bytes(1, 'big')
            sock.sendall(header + message)
            
            rtt_time = time.time() - start_time
            operation_type = data.get('type', 'unknown')
            self.performance_monitor.record_rtt(f"send_{operation_type}", rtt_time)
            
        except Exception as e:
            print(f"[THIRD PARTY] Error sending data: {e}")
            raise

    def _receive_json_compressed(self, sock):
        """Receive compressed JSON/pickle data"""
        try:
            start_time = time.time()
            
            # Receive header
            header = sock.recv(5)
            if not header or len(header) < 5:
                return None
            
            message_len = int.from_bytes(header[:4], 'big')
            compressed = bool(header[4])
            
            # Receive message
            chunks = []
            bytes_recd = 0
            
            while bytes_recd < message_len:
                chunk = sock.recv(min(message_len - bytes_recd, 8192))
                if not chunk:
                    raise RuntimeError("Socket connection broken")
                chunks.append(chunk)
                bytes_recd += len(chunk)
            
            message = b''.join(chunks)
            
            # Decompress if needed
            if compressed:
                message = zlib.decompress(message)
            
            # Try pickle first, then JSON
            try:
                data = pickle.loads(message)
            except:
                data = json.loads(message.decode('utf-8'))
            
            rtt_time = time.time() - start_time
            operation_type = data.get('type', 'unknown')
            self.performance_monitor.record_rtt(f"receive_{operation_type}", rtt_time)
            
            return data
        except Exception as e:
            print(f"[THIRD PARTY] Error receiving data: {e}")
            return None

    def assign_records_to_clusters_direct(self) -> List[np.ndarray]:
        """
        CORRECT: Assign records using direct distances to RE-ENCRYPTED centroids
        NO UDM - computes E(point - centroid) directly
        
        Returns: List of k arrays, each containing member indices
        """
        print("[THIRD PARTY] Computing E(point - centroid) for all points...")
        
        # Calculate encrypted distances directly (NO UDM!)
        encrypted_distances = calculate_encrypted_distances_vectorized(
            self.encrypted_dataset,
            self.current_centroids
        )
        
        print(f"[THIRD PARTY] Requesting distance decryption from data owner...")
        
        # Request data owner to decrypt and find minimums
        request = {
            'type': 'minimum_distance_request',
            'encrypted_distances': encrypted_distances  # (n, k, d, m) NumPy array
        }
        
        self._send_json_compressed(self.client_socket, request)
        response = self._receive_json_compressed(self.client_socket)
        
        if response is None or response['type'] != 'cluster_assignments':
            raise Exception("Failed to receive cluster assignments from data owner.")
        
        assignments = response['assignments']  # NumPy array
        
        # Convert assignments to cluster lists
        clusters = [np.where(assignments == i)[0] for i in range(self.k)]
        
        # Update current assignments
        self.current_cluster_assignments = assignments
        
        return clusters

    def request_reencrypted_centroids(
        self,
        cluster_sums: np.ndarray,
        cluster_sizes: np.ndarray
    ) -> np.ndarray:
        """
        Request data owner to:
        1. Decrypt cluster sums
        2. Compute means
        3. RE-ENCRYPT means as new centroids
        
        NO SHIFT MATRICES - centroids are re-encrypted fresh each time
        
        Args:
            cluster_sums: (k, d, m) array
            cluster_sizes: (k,) array
        Returns: (k, d, m) array of RE-ENCRYPTED centroids
        """
        print("[THIRD PARTY] Requesting RE-ENCRYPTED centroids from data owner...")
        
        request = {
            'type': 'centroid_mean_request',
            'cluster_sums': cluster_sums,
            'cluster_sizes': cluster_sizes
        }
        
        self._send_json_compressed(self.client_socket, request)
        response = self._receive_json_compressed(self.client_socket)
        
        if response is None or response['type'] != 'encrypted_centroids':
            raise Exception("Failed to receive re-encrypted centroids from data owner.")
        
        return response['centroids']  # NumPy array - freshly re-encrypted!

    def handle_empty_clusters(self, clusters: List[np.ndarray]) -> List[np.ndarray]:
        """Handle empty clusters by reassigning points"""
        for i, cluster in enumerate(clusters):
            if len(cluster) == 0:
                print(f"[THIRD PARTY] WARNING: Empty cluster {i}, reassigning")
                
                # Find largest cluster
                largest_idx = max(range(len(clusters)), key=lambda x: len(clusters[x]))
                
                if len(clusters[largest_idx]) > 1:
                    # Move a point from largest cluster to empty cluster
                    point_to_move = clusters[largest_idx][0]
                    clusters[i] = np.array([point_to_move])
                    clusters[largest_idx] = clusters[largest_idx][1:]
        
        return clusters

    def check_convergence(
        self,
        current_assignments: np.ndarray,
        previous_assignments: np.ndarray,
        consecutive_same: int
    ) -> Tuple[bool, int]:
        """
        Multi-criteria convergence check
        
        Returns: (has_converged, consecutive_same_count)
        """
        # Criterion: Same assignments
        if previous_assignments is not None:
            if np.array_equal(current_assignments, previous_assignments):
                consecutive_same += 1
                if consecutive_same >= 3:
                    print(f"[THIRD PARTY] CONVERGED - Stable assignments for {consecutive_same} iterations")
                    return True, consecutive_same
            else:
                consecutive_same = 0
        
        return False, consecutive_same

    def start_client(self):
        """Start CORRECT third party client - NO UDM, NO SHIFTS"""
        self.performance_monitor.start_monitoring()
        self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        
        try:
            print(f"\n[THIRD PARTY] Connecting to data owner at localhost:12345")
            self.client_socket.connect(('10.240.146.32', 12345))
            print("[THIRD PARTY] Connected to data owner")
            
            # Receive encrypted data (NO UDM!)
            print("[THIRD PARTY] Waiting for encrypted dataset from data owner...")
            initial_data = self._receive_json_compressed(self.client_socket)
            
            if initial_data and initial_data['type'] == 'initial_data':
                self.encrypted_dataset = initial_data['encrypted_dataset']  # NO UDM!
                self.k = initial_data['k']
                self.num_records = initial_data['num_records']
                self.num_attributes = initial_data['num_attributes']
                self.attributes = initial_data['attribute_names']
                
                print("[THIRD PARTY] Received encrypted dataset:")
                print(f"  - Records: {self.num_records}")
                print(f"  - Attributes: {self.num_attributes}")
                print(f"  - Clusters requested: {self.k}")
                print(f"  - Encrypted dataset shape: {self.encrypted_dataset.shape}")
                print(f"  - NO UDM received (correct approach!)")
                print(f"  - Attributes: {self.attributes}")
            else:
                raise Exception("Failed to receive initial data.")
            
            # K-means++ initialization
            print(f"\n[THIRD PARTY] Initializing with K-means++...")
            init_centroids = kmeans_plus_plus_init(self.encrypted_dataset, self.k)
            
            # Initial centroids are just copies of selected data points
            self.current_centroids = np.array([self.encrypted_dataset[idx] for idx in init_centroids])
            
            previous_assignments = None
            iteration = 0
            consecutive_same_assignments = 0
            
            print(f"\n[THIRD PARTY] Starting CORRECT k-means (NO UDM, NO SHIFTS)")
            print(f"[THIRD PARTY] Method: Direct distance computation with re-encrypted centroids")
            
            max_iterations = 100
            while iteration < max_iterations:
                iteration += 1
                iteration_start = time.time()
                print(f"\n[THIRD PARTY] === Iteration {iteration} ===")
                
                # STEP 1: Assign using direct distances (NO UDM!)
                clusters = self.assign_records_to_clusters_direct()
                
                cluster_sizes = [len(c) for c in clusters]
                print(f"[THIRD PARTY] Cluster sizes: {cluster_sizes}")
                
                # Handle empty clusters
                clusters = self.handle_empty_clusters(clusters)
                
                # Check convergence
                has_converged, consecutive_same_assignments = self.check_convergence(
                    self.current_cluster_assignments,
                    previous_assignments,
                    consecutive_same_assignments
                )
                
                if has_converged:
                    break
                
                # STEP 2: Compute cluster sums
                cluster_sums, cluster_size_array = calculate_cluster_sums_vectorized(
                    clusters, self.encrypted_dataset
                )
                
                # STEP 3: Request RE-ENCRYPTED centroids (NO SHIFTS!)
                new_centroids = self.request_reencrypted_centroids(
                    cluster_sums, cluster_size_array
                )
                
                print(f"[THIRD PARTY] Received RE-ENCRYPTED centroids (fresh encryption)")
                
                # Update for next iteration
                previous_assignments = self.current_cluster_assignments.copy()
                self.current_centroids = new_centroids
                
                # Record iteration time
                iteration_time = time.time() - iteration_start
                self.performance_monitor.record_iteration_time(iteration, iteration_time)
                print(f"[THIRD PARTY] Iteration {iteration} completed in {iteration_time:.3f}s")
            
            # Send final results
            print(f"\n[THIRD PARTY] Clustering completed after {iteration} iterations")
            
            # Convert clusters to dictionary format
            final_cluster_assignments = {}
            for i, cluster in enumerate(clusters):
                final_cluster_assignments[str(i)] = cluster.tolist()
            
            final_results = {
                'type': 'final_results',
                'iterations': iteration,
                'cluster_assignments': final_cluster_assignments,
                'final_centroids': self.current_centroids
            }
            
            self._send_json_compressed(self.client_socket, final_results)
            print("[THIRD PARTY] Sent final results to data owner")
        
        except Exception as e:
            print(f"[THIRD PARTY] Client error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            self.performance_monitor.stop_monitoring()
            
            perf_stats = self.performance_monitor.get_statistics()
            
            print(f"\n=== THIRD PARTY PERFORMANCE SUMMARY ===")
            print(f"Total Runtime: {perf_stats['total_runtime']:.2f} seconds")
            print(f"Total Iterations: {perf_stats['total_iterations']}")
            print(f"CPU Usage - Avg: {perf_stats['cpu_stats']['avg_cpu']:.2f}%, "
                  f"Max: {perf_stats['cpu_stats']['max_cpu']:.2f}%")
            print(f"Network RTT - Avg: {perf_stats['rtt_stats']['avg_rtt']*1000:.2f}ms, "
                  f"Max: {perf_stats['rtt_stats']['max_rtt']*1000:.2f}ms")
            
            # Save performance data
            try:
                if self.performance_monitor.rtt_measurements:
                    rtt_df = pd.DataFrame(self.performance_monitor.rtt_measurements)
                    rtt_df.to_csv("correct_no_udm_third_party_rtt.csv", index=False)
                    print("[THIRD PARTY] Performance data saved")
                
                if self.performance_monitor.iteration_times:
                    iter_df = pd.DataFrame(self.performance_monitor.iteration_times)
                    iter_df.to_csv("correct_no_udm_third_party_iterations.csv", index=False)
            except Exception as save_error:
                print(f"[THIRD PARTY] Error saving performance data: {save_error}")
            
            if self.client_socket:
                self.client_socket.close()
            print("[THIRD PARTY] Connection closed")

if __name__ == "__main__":
    print("=" * 80)
    print("MATHEMATICALLY CORRECT Third Party - NO UDM, NO SHIFT MATRICES")
    print("Implements direct distance computation with re-encrypted centroids")
    print("As proven correct in technical report Section 6")
    print("=" * 80)
    
    party = CorrectThirdParty()
    party.start_client()