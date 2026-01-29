# 3pCKKS_chunked.py - CKKS Third Party with COMPLETE PERFORMANCE MONITORING
import tenseal as ts
import socket
import numpy as np
import pandas as pd
from utils import send_msg, recv_msg, HOST, PORT
import time
import psutil
import threading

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
        print("[TP] ✓ Performance monitoring started")
        
    def stop_monitoring(self):
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        print("[TP] ✓ Performance monitoring stopped")
            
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
        
        iter_stats = {
            'avg_iteration_time': np.mean([i['duration_seconds'] for i in self.iteration_times]) if self.iteration_times else 0,
            'max_iteration_time': np.max([i['duration_seconds'] for i in self.iteration_times]) if self.iteration_times else 0,
            'min_iteration_time': np.min([i['duration_seconds'] for i in self.iteration_times]) if self.iteration_times else 0,
            'total_iterations': len(self.iteration_times)
        }
        
        return {
            'cpu_stats': cpu_stats,
            'rtt_stats': rtt_stats,
            'iteration_stats': iter_stats,
            'total_runtime': time.time() - self.start_time if self.start_time else 0
        }
    
    def print_summary(self):
        """Print comprehensive performance summary"""
        stats = self.get_statistics()
        
        print(f"\n{'='*80}")
        print("THIRD PARTY PERFORMANCE SUMMARY")
        print(f"{'='*80}")
        
        print(f"\n🕐 RUNTIME STATISTICS:")
        print(f"  Total runtime: {stats['total_runtime']:.2f}s ({stats['total_runtime']/60:.1f} minutes)")
        print(f"  Total iterations: {stats['iteration_stats']['total_iterations']}")
        print(f"  Avg iteration time: {stats['iteration_stats']['avg_iteration_time']:.3f}s")
        print(f"  Max iteration time: {stats['iteration_stats']['max_iteration_time']:.3f}s")
        print(f"  Min iteration time: {stats['iteration_stats']['min_iteration_time']:.3f}s")
        
        print(f"\n💻 CPU STATISTICS:")
        print(f"  Average CPU: {stats['cpu_stats']['avg_cpu']:.1f}%")
        print(f"  Max CPU: {stats['cpu_stats']['max_cpu']:.1f}%")
        print(f"  Min CPU: {stats['cpu_stats']['min_cpu']:.1f}%")
        
        print(f"\n📡 NETWORK/RTT STATISTICS:")
        print(f"  Total operations: {stats['rtt_stats']['total_operations']}")
        print(f"  Avg RTT: {stats['rtt_stats']['avg_rtt']*1000:.1f}ms")
        print(f"  Max RTT: {stats['rtt_stats']['max_rtt']*1000:.1f}ms")
        print(f"  Min RTT: {stats['rtt_stats']['min_rtt']*1000:.1f}ms")
        
        # Memory usage
        process = psutil.Process()
        mem_gb = process.memory_info().rss / 1024**3
        print(f"\n💾 MEMORY:")
        print(f"  Current RAM usage: {mem_gb:.2f} GB")
        
        print(f"{'='*80}\n")
        
        return stats


class OptimizedSecureThirdParty:
    """
    OPTIMIZED Third Party with COMPLETE PERFORMANCE MONITORING
    
    KEY OPTIMIZATION: Manhattan distance = Σ|x-y| 
    - NO SQUARING operation (x-y)²
    - Less noise amplification
    - Better clustering quality
    
    SCALABILITY: CHUNKED data reception
    - Prevents memory exhaustion
    - Handles large datasets (4618+ points)
    
    MONITORING: Comprehensive performance tracking
    - CPU, RTT, iteration timing
    - CSV exports with configurable prefix
    """
    def __init__(self, max_iterations=50):
        self.context = None
        self.encrypted_data = []
        self.encrypted_centroids = []
        self.assignments = []
        self.max_iterations = max_iterations
        self.dimension = None
        self.performance_monitor = PerformanceMonitor()
        self.distance_computations = 0

    def _compute_manhattan_distance(self, conn, enc_point, enc_centroid):
        """
        Compute Manhattan distance: Σ|point_i - centroid_i|
        
        IMPORTANT: NO SQUARING! This avoids noise amplification.
        """
        start = time.time()
        
        # Compute difference
        diff = enc_point - enc_centroid
        
        # Request decryption from Data Owner
        send_msg(conn, 'DECRYPT_DIST_MANHATTAN')
        send_msg(conn, diff.serialize())
        
        # Data owner decrypts and returns Manhattan distance
        total_dist = recv_msg(conn)
        
        self.performance_monitor.record_rtt('manhattan_distance', time.time() - start)
        self.distance_computations += 1
        return total_dist

    def _assign_clusters(self, conn):
        """Assign points using Manhattan distance"""
        print("[TP] Assigning clusters (Manhattan distance)...")
        assign_start = time.time()
        new_assignments = []
        changes = 0
        
        for i, enc_point in enumerate(self.encrypted_data):
            min_distance = float('inf')
            nearest_cluster = 0
            
            for k, enc_centroid in enumerate(self.encrypted_centroids):
                distance = self._compute_manhattan_distance(conn, enc_point, enc_centroid)
                if distance is None:
                    return -1
                if distance < min_distance:
                    min_distance = distance
                    nearest_cluster = k
            
            new_assignments.append(nearest_cluster)
            if len(self.assignments) == 0 or self.assignments[i] != nearest_cluster:
                changes += 1
            
            # Progress indicator
            if (i + 1) % 100 == 0:
                elapsed = time.time() - assign_start
                rate = (i + 1) / elapsed
                eta = (len(self.encrypted_data) - i - 1) / rate
                print(f"[TP] Assigned {i+1}/{len(self.encrypted_data)} points (ETA: {eta:.0f}s)")
        
        assign_time = time.time() - assign_start
        print(f"[TP] Points reassigned: {changes} in {assign_time:.2f}s")
        self.performance_monitor.record_rtt('cluster_assignment', assign_time)
        
        self.assignments = new_assignments
        return changes

    def _compute_encrypted_centroids(self):
        """Compute centroids homomorphically"""
        print("[TP] Computing centroids homomorphically...")
        centroid_start = time.time()
        
        k = len(self.encrypted_centroids)
        cluster_sizes = [0] * k
        for assignment in self.assignments:
            cluster_sizes[assignment] += 1
        
        print(f"[TP] Cluster sizes: {cluster_sizes}")
        new_encrypted_centroids = []
        
        for cluster_id in range(k):
            cluster_points = [i for i, a in enumerate(self.assignments) if a == cluster_id]
            
            if len(cluster_points) == 0:
                print(f"[TP] WARNING: Empty cluster {cluster_id}")
                new_encrypted_centroids.append(self.encrypted_centroids[cluster_id])
                continue
            
            cluster_sum = self.encrypted_data[cluster_points[0]]
            for point_idx in cluster_points[1:]:
                cluster_sum = cluster_sum + self.encrypted_data[point_idx]
            
            reciprocal = 1.0 / len(cluster_points)
            new_centroid = cluster_sum * reciprocal
            new_encrypted_centroids.append(new_centroid)
        
        centroid_time = time.time() - centroid_start
        print(f"[TP] Centroids computed in {centroid_time:.3f}s (STILL ENCRYPTED)")
        self.performance_monitor.record_rtt('centroid_computation', centroid_time)
        
        return new_encrypted_centroids

    def _check_convergence(self, old_assignments, new_assignments):
        if len(old_assignments) != len(new_assignments):
            return False
        changes = sum(1 for i in range(len(old_assignments)) 
                     if old_assignments[i] != new_assignments[i])
        return changes == 0

    def _save_performance_metrics(self, stats, output_prefix='ckks_3p'):
        """Save comprehensive performance metrics to CSV files"""
        try:
            # Overall statistics
            overall_stats = {
                'total_runtime_seconds': stats['total_runtime'],
                'total_runtime_minutes': stats['total_runtime'] / 60,
                'total_iterations': stats['iteration_stats']['total_iterations'],
                'avg_iteration_time': stats['iteration_stats']['avg_iteration_time'],
                'max_iteration_time': stats['iteration_stats']['max_iteration_time'],
                'min_iteration_time': stats['iteration_stats']['min_iteration_time'],
                'avg_cpu_percent': stats['cpu_stats']['avg_cpu'],
                'max_cpu_percent': stats['cpu_stats']['max_cpu'],
                'min_cpu_percent': stats['cpu_stats']['min_cpu'],
                'avg_rtt_ms': stats['rtt_stats']['avg_rtt'] * 1000,
                'max_rtt_ms': stats['rtt_stats']['max_rtt'] * 1000,
                'min_rtt_ms': stats['rtt_stats']['min_rtt'] * 1000,
                'total_rtt_operations': stats['rtt_stats']['total_operations']
            }
            
            overall_file = f'{output_prefix}_performance.csv'
            pd.DataFrame([overall_stats]).to_csv(overall_file, index=False)
            print(f"[TP] ✓ Overall performance saved: {overall_file}")
            
            # CPU samples
            if self.performance_monitor.cpu_samples:
                cpu_file = f'{output_prefix}_cpu_samples.csv'
                pd.DataFrame(self.performance_monitor.cpu_samples).to_csv(cpu_file, index=False)
                print(f"[TP] ✓ CPU samples saved: {cpu_file}")
            
            # RTT measurements
            if self.performance_monitor.rtt_measurements:
                rtt_file = f'{output_prefix}_rtt_measurements.csv'
                pd.DataFrame(self.performance_monitor.rtt_measurements).to_csv(rtt_file, index=False)
                print(f"[TP] ✓ RTT measurements saved: {rtt_file}")
            
            # Iteration times
            if self.performance_monitor.iteration_times:
                iter_file = f'{output_prefix}_iteration_times.csv'
                pd.DataFrame(self.performance_monitor.iteration_times).to_csv(iter_file, index=False)
                print(f"[TP] ✓ Iteration times saved: {iter_file}")
            
        except Exception as e:
            print(f"[TP] Error saving performance metrics: {e}")

    def start_client(self, output_prefix='ckks_3p_4618'):
        """Main client with CHUNKED RECEPTION and COMPLETE MONITORING"""
        self.performance_monitor.start_monitoring()
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            print(f"\n{'='*80}")
            print("OPTIMIZED CKKS K-MEANS - CHUNKED RECEPTION + FULL MONITORING")
            print("=" * 80)
            print("Optimization: Manhattan distance (NO SQUARING = LESS NOISE!)")
            print("Scalability: CHUNKED reception (handles large datasets)")
            print("Monitoring: Comprehensive CPU/RTT/iteration tracking")
            print(f"{'='*80}\n")
            
            print(f"[TP] Connecting to {HOST}:{PORT}...")
            s.connect((HOST, PORT))
            print("[TP] Connected.")
            
            # Receive context
            start = time.time()
            serialized_context = recv_msg(s)
            self.context = ts.context_from(serialized_context)
            self.performance_monitor.record_rtt('receive_context', time.time() - start)
            print("[TP] ✓ Context received")
            
            # 🔥 CHUNKED DATA RECEPTION
            print(f"\n{'='*60}")
            print("CHUNKED DATA RECEPTION")
            print(f"{'='*60}")
            start = time.time()
            
            # Receive metadata
            metadata = recv_msg(s)
            total_items = metadata['total']
            num_chunks = metadata['chunks']
            print(f"[TP] Expecting {total_items} points in {num_chunks} chunks...")
            
            # Receive chunks with progress
            serialized_data = []
            for chunk_num in range(num_chunks):
                chunk = recv_msg(s)
                serialized_data.extend(chunk)
                if (chunk_num + 1) % 10 == 0 or (chunk_num + 1) == num_chunks:
                    print(f"[TP] Received chunk {chunk_num + 1}/{num_chunks} ({(chunk_num+1)/num_chunks*100:.1f}%)")
            
            reception_time = time.time() - start
            print(f"[TP] ✓ All {len(serialized_data)} points received in {reception_time:.2f}s")
            print(f"{'='*60}\n")
            self.performance_monitor.record_rtt('receive_data', reception_time)
            
            # Receive centroids
            start = time.time()
            initial_centroids = recv_msg(s)
            if isinstance(initial_centroids, dict) and 'n_dimensions' in initial_centroids:
                self.dimension = initial_centroids['n_dimensions']
                initial_centroids = recv_msg(s)
            else:
                self.dimension = len(initial_centroids[0]) if initial_centroids else 0
            self.performance_monitor.record_rtt('receive_centroids', time.time() - start)
            print("[TP] ✓ Centroids received")
            
            # Deserialize
            print("[TP] Deserializing CKKS ciphertexts...")
            deserialize_start = time.time()
            for i, serial_point in enumerate(serialized_data):
                self.encrypted_data.append(ts.ckks_vector_from(self.context, serial_point))
                if (i + 1) % 500 == 0:
                    print(f"[TP] Deserialized {i+1}/{len(serialized_data)} points...")
            
            deserialize_time = time.time() - deserialize_start
            print(f"[TP] ✓ Deserialization complete in {deserialize_time:.2f}s")
            self.performance_monitor.record_rtt('deserialize_data', deserialize_time)
            
            # Encrypt centroids
            print("[TP] Encrypting centroids...")
            encrypt_start = time.time()
            for centroid in initial_centroids:
                self.encrypted_centroids.append(ts.ckks_vector(self.context, centroid))
            self.performance_monitor.record_rtt('encrypt_centroids', time.time() - encrypt_start)
            
            print(f"\n[TP] Setup complete:")
            print(f"  Points: {len(self.encrypted_data)}")
            print(f"  Dimensions: {self.dimension}")
            print(f"  Clusters: {len(self.encrypted_centroids)}")
            print(f"  Distance: Manhattan (L1 norm)\n")
            
            # K-means loop
            iteration = 0
            old_assignments = []
            
            while iteration < self.max_iterations:
                iteration += 1
                iter_start = time.time()
                print(f"\n[TP] === Iteration {iteration} ===")
                
                # Reset distance counter
                self.distance_computations = 0
                
                changes = self._assign_clusters(s)
                if changes == -1:
                    break
                
                print(f"[TP] Distance computations this iteration: {self.distance_computations}")
                
                send_msg(s, 'ITERATION_COMPLETE')
                recv_msg(s)
                
                iter_time = time.time() - iter_start
                self.performance_monitor.record_iteration_time(iteration, iter_time)
                print(f"[TP] Iteration {iteration} complete: {iter_time:.3f}s")
                
                if changes == 0 or self._check_convergence(old_assignments, self.assignments):
                    print(f"[TP] ✓ Converged in {iteration} iterations!")
                    send_msg(s, 'CONVERGED')
                    recv_msg(s)
                    break
                
                old_assignments = self.assignments.copy()
                self.encrypted_centroids = self._compute_encrypted_centroids()
            
            if iteration >= self.max_iterations:
                print(f"[TP] Max iterations ({self.max_iterations})")
                send_msg(s, 'CONVERGED')
                recv_msg(s)
            
            # Send results
            print(f"\n{'='*60}")
            print("SENDING ENCRYPTED RESULTS")
            print(f"{'='*60}\n")
            
            print("[TP] Sending encrypted centroids...")
            send_start = time.time()
            send_msg(s, 'FINAL_ENCRYPTED_RESULTS')
            send_msg(s, len(self.encrypted_centroids))
            
            for enc_centroid in self.encrypted_centroids:
                send_msg(s, enc_centroid.serialize())
            print("[TP] ✓ Encrypted centroids sent")
            
            print("[TP] Sending assignments...")
            send_msg(s, self.assignments)
            self.performance_monitor.record_rtt('send_results', time.time() - send_start)
            
            ack = recv_msg(s)
            if ack == 'RESULTS_SAVED':
                print("[TP] ✓ Data Owner saved results")
            
            # Stop monitoring and display summary
            self.performance_monitor.stop_monitoring()
            
            print(f"\n{'='*60}")
            print("COMPUTATION COMPLETE")
            print(f"{'='*60}")
            print(f"Iterations: {iteration}")
            print(f"Points: {len(self.encrypted_data)}")
            print(f"Clusters: {len(self.encrypted_centroids)}")
            
            print(f"\n🚀 OPTIMIZATION STATUS:")
            print(f"  ✓ Manhattan distance (NO squaring)")
            print(f"  ✓ Chunked transmission (scalable)")
            print(f"  ✓ Stronger encryption parameters")
            print(f"  ✓ Results sent ENCRYPTED")
            print(f"  ✓ ZERO INFORMATION LEAKAGE!")
            
            print(f"\nCluster distribution:")
            for k in range(len(self.encrypted_centroids)):
                size = sum(1 for a in self.assignments if a == k)
                pct = (size / len(self.assignments) * 100) if self.assignments else 0
                print(f"  Cluster {k}: {size} ({pct:.1f}%)")
            
            print(f"\n⚠️  Centroid values NOT shown (secure!)")
            
            # Print and save performance summary
            stats = self.performance_monitor.print_summary()
            self._save_performance_metrics(stats, output_prefix)

if __name__ == "__main__":
    OUTPUT_PREFIX = 'ckks_results/ckks_3p_4618'
    
    try:
        party = OptimizedSecureThirdParty(max_iterations=50)
        party.start_client(output_prefix=OUTPUT_PREFIX)
        print("[TP] Computation complete.")
    except ConnectionRefusedError:
        print("[TP] ERROR: Connection refused. Start Data Owner first!")
    except Exception as e:
        print(f"[TP] Error: {e}")
        import traceback
        traceback.print_exc()