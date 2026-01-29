# 3P_bgv_chunked.py - BGV Third Party with Centroid Update Protocol & Performance Monitoring

import numpy as np
import socket
import time
import os
import gc
import seal
import psutil
import threading
import pandas as pd
from comm_utils import send_msg, recv_msg, HOST, PORT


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
        """Record round-trip time for an operation"""
        self.rtt_measurements.append({
            'operation': operation_type,
            'rtt_seconds': rtt_time,
            'timestamp': time.time() - self.start_time if self.start_time else 0
        })
        
    def record_iteration_time(self, iteration: int, duration: float):
        """Record iteration timing"""
        self.iteration_times.append({
            'iteration': iteration,
            'duration_seconds': duration,
            'timestamp': time.time() - self.start_time if self.start_time else 0
        })
        
    def get_statistics(self):
        """Get aggregated statistics"""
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
        """Print performance summary"""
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


class SecureBGVThirdParty:
    """BGV Third Party with Centroid Update Protocol & Performance Monitoring"""
    def __init__(self):
        self.context = None
        self.public_key = None
        self.relin_keys = None
        self.encryptor = None
        self.evaluator = None
        self.encoder = None
        
        self.encrypted_data = []
        self.centroids_scaled = None
        self.n_features = 0
        self.k = 0
        self.scaling_factor = 0
        self.slot_count = 0
        self.plain_modulus = 0
        
        self.performance_monitor = PerformanceMonitor()
        self.distance_computations = 0

    def _setup_bgv_context(self, params_data, public_key_bytes, relin_keys_bytes):
        """Setup BGV context"""
        print("\n" + "="*80)
        print("[TP] BGV CONTEXT SETUP")
        print("="*80)
        
        try:
            poly_modulus_degree = params_data['poly_modulus_degree']
            plain_modulus = params_data['plain_modulus']
            self.scaling_factor = params_data['scaling_factor']
            self.n_features = params_data['n_features']
            self.plain_modulus = plain_modulus
            
            print(f"[TP] Poly modulus degree: {poly_modulus_degree}")
            print(f"[TP] Plain modulus: {plain_modulus:,}")
            print(f"[TP] Scaling factor: {self.scaling_factor:,}")
            print(f"[TP] Features: {self.n_features}")
            
            parms = seal.EncryptionParameters(seal.scheme_type.bgv)
            parms.set_poly_modulus_degree(poly_modulus_degree)
            parms.set_coeff_modulus(seal.CoeffModulus.BFVDefault(poly_modulus_degree))
            parms.set_plain_modulus(plain_modulus)
            
            self.context = seal.SEALContext(parms)
            print(f"[TP] Context created successfully")
            
            print("[TP] Loading public key...")
            with open('temp_public_key.seal', 'wb') as f:
                f.write(public_key_bytes)
            
            self.public_key = seal.PublicKey()
            self.public_key.load(self.context, 'temp_public_key.seal')
            os.remove('temp_public_key.seal')
            print("[TP] ✓ Public key loaded")
            
            print("[TP] Loading relin keys...")
            with open('temp_relin_keys.seal', 'wb') as f:
                f.write(relin_keys_bytes)
            
            self.relin_keys = seal.RelinKeys()
            self.relin_keys.load(self.context, 'temp_relin_keys.seal')
            os.remove('temp_relin_keys.seal')
            print("[TP] ✓ Relin keys loaded")
            
            self.encryptor = seal.Encryptor(self.context, self.public_key)
            self.evaluator = seal.Evaluator(self.context)
            self.encoder = seal.BatchEncoder(self.context)
            
            self.slot_count = self.encoder.slot_count()
            
            print(f"[TP] Batch encoder slot count: {self.slot_count}")
            print("[TP] ✓ BGV context ready")
            print("="*80 + "\n")
            
            return True
            
        except Exception as e:
            print(f"[TP] ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _load_encrypted_data(self, serialized_data):
        """Load encrypted data"""
        print(f"[TP] Loading encrypted data into memory...")
        start_time = time.time()
        
        self.encrypted_data = []
        
        for i, serialized_point in enumerate(serialized_data):
            encrypted_point = []
            
            for j, cipher_bytes in enumerate(serialized_point):
                temp_name = f'temp_data_{i}_{j}.seal'
                
                with open(temp_name, 'wb') as f:
                    f.write(cipher_bytes)
                
                cipher = seal.Ciphertext()
                cipher.load(self.context, temp_name)
                encrypted_point.append(cipher)
                
                os.remove(temp_name)
            
            self.encrypted_data.append(encrypted_point)
            
            if (i + 1) % 100 == 0:
                print(f"[TP] Loaded {i+1}/{len(serialized_data)} encrypted points...")
        
        load_time = time.time() - start_time
        print(f"[TP] ✓ Loaded {len(self.encrypted_data)} encrypted points in {load_time:.2f}s")
        self.performance_monitor.record_rtt('load_encrypted_data', load_time)
        
        return True

    def _load_initial_centroids(self, centroids_list):
        """Load initial centroids"""
        self.centroids_scaled = np.array(centroids_list, dtype=np.int64)
        self.k = len(self.centroids_scaled)
        
        print(f"[TP] ✓ Loaded {self.k} initial centroids")
        print(f"[TP] Centroid shape: {self.centroids_scaled.shape}")
        
        return True

    def _compute_encrypted_difference(self, encrypted_point, centroid_scaled, conn):
        """Compute encrypted difference"""
        try:
            op_start = time.time()
            
            encrypted_diff = []
            
            for feature_idx in range(self.n_features):
                enc_feature = encrypted_point[feature_idx]
                
                centroid_val = int(centroid_scaled[feature_idx])
                int_vec = [centroid_val] + [0] * (self.slot_count - 1)
                plain_centroid = self.encoder.encode(int_vec)
                
                diff = self.evaluator.sub_plain(enc_feature, plain_centroid)
                
                encrypted_diff.append(diff)
            
            serialized_diff = []
            for idx, cipher in enumerate(encrypted_diff):
                temp_name = f'temp_send_diff_{idx}.seal'
                cipher.save(temp_name)
                
                with open(temp_name, 'rb') as f:
                    cipher_bytes = f.read()
                
                serialized_diff.append(cipher_bytes)
                os.remove(temp_name)
            
            send_msg(conn, 'DECRYPT_DIST_MANHATTAN')
            send_msg(conn, serialized_diff)
            
            manhattan_dist = recv_msg(conn)
            
            op_time = time.time() - op_start
            self.performance_monitor.record_rtt('distance_computation', op_time)
            self.distance_computations += 1
            
            return manhattan_dist
            
        except Exception as e:
            print(f"[TP] Error computing distance: {e}")
            return None

    def _assign_clusters(self, conn):
        """Assign points to clusters"""
        assignments = []
        n_points = len(self.encrypted_data)
        
        print(f"[TP] Assigning {n_points} points to {self.k} clusters...")
        assign_start = time.time()
        
        for pt_idx, encrypted_point in enumerate(self.encrypted_data):
            distances = []
            
            for c_idx in range(self.k):
                manhattan_dist = self._compute_encrypted_difference(
                    encrypted_point,
                    self.centroids_scaled[c_idx],
                    conn
                )
                distances.append(manhattan_dist)
            
            nearest_cluster = np.argmin(distances)
            assignments.append(nearest_cluster)
            
            if (pt_idx + 1) % 50 == 0:
                elapsed = time.time() - assign_start
                rate = (pt_idx + 1) / elapsed
                eta = (n_points - pt_idx - 1) / rate
                print(f"[TP] Assigned {pt_idx+1}/{n_points} points... (ETA: {eta:.0f}s)")
        
        assign_time = time.time() - assign_start
        print(f"[TP] ✓ Assignment complete in {assign_time:.2f}s")
        self.performance_monitor.record_rtt('cluster_assignment', assign_time)
        
        return np.array(assignments)

    def _encrypt_centroids(self):
        """Encrypt final centroids"""
        encrypt_start = time.time()
        encrypted_centroids = []
        
        for centroid in self.centroids_scaled:
            encrypted_centroid = []
            
            for feature_val in centroid:
                int_vec = [int(feature_val)] + [0] * (self.slot_count - 1)
                plain = self.encoder.encode(int_vec)
                cipher = self.encryptor.encrypt(plain)
                encrypted_centroid.append(cipher)
            
            encrypted_centroids.append(encrypted_centroid)
        
        encrypt_time = time.time() - encrypt_start
        print(f"[TP] ✓ Encrypted {len(encrypted_centroids)} centroids in {encrypt_time:.3f}s")
        self.performance_monitor.record_rtt('encrypt_centroids', encrypt_time)
        
        return encrypted_centroids

    def start_client(self, max_iterations=10, output_prefix='3p_bgv'):
        """Main client loop with CENTROID UPDATE PROTOCOL"""
        print("\n" + "="*80)
        print("[TP] BGV SECURE K-MEANS - WITH CENTROID UPDATE")
        print("Exact Integer Arithmetic + Manhattan Distance")
        print("="*80)
        
        # Start performance monitoring
        self.performance_monitor.start_monitoring()
        
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                print(f"[TP] Connecting to {HOST}:{PORT}...")
                s.connect((HOST, PORT))
                print(f"[TP] Connected to Data Owner.")
                
                # Receive parameters
                print("[TP] Receiving parameters...")
                start = time.time()
                params_data = recv_msg(s)
                if params_data is None:
                    print("[TP] ERROR: Failed to receive parameters")
                    return
                self.performance_monitor.record_rtt('recv_params', time.time()-start)
                print(f"[TP] ✓ Received parameters")
                
                # Receive keys
                print("[TP] Receiving public key...")
                start = time.time()
                public_key_bytes = recv_msg(s)
                if public_key_bytes is None:
                    print("[TP] ERROR: Failed to receive public key")
                    return
                self.performance_monitor.record_rtt('recv_public_key', time.time()-start)
                print(f"[TP] ✓ Received public key ({len(public_key_bytes):,} bytes)")
                
                print("[TP] Receiving relin keys...")
                start = time.time()
                relin_keys_bytes = recv_msg(s)
                if relin_keys_bytes is None:
                    print("[TP] ERROR: Failed to receive relin keys")
                    return
                self.performance_monitor.record_rtt('recv_relin_keys', time.time()-start)
                print(f"[TP] ✓ Received relin keys ({len(relin_keys_bytes):,} bytes)")
                
                # Setup BGV context
                setup_start = time.time()
                if not self._setup_bgv_context(params_data, public_key_bytes, relin_keys_bytes):
                    print("[TP] ERROR: Failed to setup BGV context")
                    return
                self.performance_monitor.record_rtt('setup_context', time.time()-setup_start)
                
                # CHUNKED DATA RECEPTION
                print("\n" + "="*80)
                print("[TP] CHUNKED DATA RECEPTION")
                print("="*80)
                
                start = time.time()
                metadata = recv_msg(s)
                if metadata is None:
                    print("[TP] ERROR: Failed to receive metadata")
                    return
                
                total_items = metadata['total']
                num_chunks = metadata['chunks']
                chunk_size = metadata.get('chunk_size', 5)
                
                print(f"[TP] Expected: {total_items} points in {num_chunks} chunks")
                print(f"[TP] Chunk size: {chunk_size} points")
                print(f"[TP] Starting reception...")
                
                serialized_data = []
                reception_start = time.time()
                total_bytes_received = 0
                last_gb_milestone = 0
                
                for chunk_num in range(num_chunks):
                    chunk = recv_msg(s)
                    if chunk is None:
                        print(f"[TP] ERROR: Failed to receive chunk {chunk_num+1}")
                        return
                    
                    import sys
                    chunk_bytes = sys.getsizeof(chunk)
                    total_bytes_received += chunk_bytes
                    
                    serialized_data.extend(chunk)
                    
                    current_gb = total_bytes_received / 1_000_000_000
                    if int(current_gb) > last_gb_milestone:
                        last_gb_milestone = int(current_gb)
                        print(f"[TP] 📊 {last_gb_milestone} GB received")
                    
                    if (chunk_num + 1) % 10 == 0 or (chunk_num + 1) == num_chunks:
                        elapsed = time.time() - reception_start
                        rate = (chunk_num + 1) / elapsed if elapsed > 0 else 0
                        eta = (num_chunks - chunk_num - 1) / rate if rate > 0 else 0
                        mb_received = total_bytes_received / 1_000_000
                        
                        print(f"[TP] Chunk {chunk_num+1}/{num_chunks} ({(chunk_num+1)/num_chunks*100:.1f}%) | "
                              f"Received: {mb_received:.0f} MB | ETA: {eta:.0f}s")
                    
                    if (chunk_num + 1) % 20 == 0:
                        gc.collect()
                
                reception_time = time.time() - reception_start
                final_mb = total_bytes_received / 1_000_000
                
                print(f"\n[TP] ✓ All chunks received!")
                print(f"[TP] Total received: {final_mb:.1f} MB ({total_bytes_received / 1_000_000_000:.2f} GB)")
                print(f"[TP] Reception time: {reception_time:.2f}s")
                print(f"[TP] Total points: {len(serialized_data)}")
                print("="*80 + "\n")
                
                self.performance_monitor.record_rtt('data_reception', reception_time)
                
                # Load encrypted data
                if not self._load_encrypted_data(serialized_data):
                    print("[TP] ERROR: Failed to load encrypted data")
                    return
                
                del serialized_data
                gc.collect()
                
                # Receive initial centroids
                print("[TP] Receiving initial centroids...")
                start = time.time()
                centroids_list = recv_msg(s)
                if centroids_list is None:
                    print("[TP] ERROR: Failed to receive initial centroids")
                    return
                self.performance_monitor.record_rtt('recv_initial_centroids', time.time()-start)
                
                if not self._load_initial_centroids(centroids_list):
                    print("[TP] ERROR: Failed to load initial centroids")
                    return
                
                print("\n" + "="*80)
                print("[TP] STARTING K-MEANS ITERATIONS WITH CENTROID UPDATE")
                print("="*80)
                
                # K-means iterations with PROPER centroid update
                for iteration in range(max_iterations):
                    iter_start = time.time()
                    
                    print(f"\n--- Iteration {iteration + 1}/{max_iterations} ---")
                    
                    # Reset distance computation counter
                    self.distance_computations = 0
                    
                    # Step 1: Assign clusters
                    assignments = self._assign_clusters(s)
                    
                    unique, counts = np.unique(assignments, return_counts=True)
                    print(f"[TP] Cluster distribution: {dict(zip(unique, counts))}")
                    print(f"[TP] Distance computations: {self.distance_computations}")
                    
                    # Step 2: Request centroid update from Data Owner
                    print(f"[TP] Requesting centroid update from Data Owner...")
                    update_start = time.time()
                    send_msg(s, 'UPDATE_CENTROIDS')
                    send_msg(s, assignments.tolist())
                    
                    # Step 3: Receive updated centroids
                    new_centroids = recv_msg(s)
                    if new_centroids is None:
                        print("[TP] ERROR: Failed to receive updated centroids")
                        break
                    update_time = time.time() - update_start
                    self.performance_monitor.record_rtt('centroid_update', update_time)
                    
                    # Step 4: Check convergence
                    old_centroids = self.centroids_scaled.copy()
                    self.centroids_scaled = np.array(new_centroids, dtype=np.int64)
                    
                    centroid_shift = np.abs(self.centroids_scaled - old_centroids).max()
                    
                    iter_time = time.time() - iter_start
                    self.performance_monitor.record_iteration_time(iteration + 1, iter_time)
                    
                    print(f"[TP] ✓ Received updated centroids")
                    print(f"[TP] Max centroid shift: {centroid_shift}")
                    print(f"[TP] Iteration time: {iter_time:.3f}s")
                    
                    send_msg(s, 'ITERATION_COMPLETE')
                    ack = recv_msg(s)
                    
                    # Step 5: Check for convergence
                    TOLERANCE = 200
                    if centroid_shift <= TOLERANCE:
                        if centroid_shift == 0:
                            print(f"\n[TP] ✅ EXACT CONVERGENCE after {iteration + 1} iterations!")
                        else:
                            print(f"\n[TP] ✅ CONVERGENCE after {iteration + 1} iterations!")
                            print(f"[TP] Final centroid shift: {centroid_shift} (tolerance: {TOLERANCE})")
                    
                        send_msg(s, 'CONVERGED')
                        ack = recv_msg(s) 
                        break
                        
                
                # Send final results
                print("\n" + "="*80)
                print("[TP] SENDING FINAL RESULTS")
                print("="*80)
                
                encrypted_centroids = self._encrypt_centroids()
                
                send_start = time.time()
                send_msg(s, 'FINAL_ENCRYPTED_RESULTS')
                send_msg(s, len(encrypted_centroids))
                
                for encrypted_centroid in encrypted_centroids:
                    serialized_centroid = []
                    for idx, cipher in enumerate(encrypted_centroid):
                        temp_name = f'temp_send_centroid_{idx}.seal'
                        cipher.save(temp_name)
                        
                        with open(temp_name, 'rb') as f:
                            cipher_bytes = f.read()
                        
                        serialized_centroid.append(cipher_bytes)
                        os.remove(temp_name)
                    
                    send_msg(s, serialized_centroid)
                
                send_msg(s, assignments.tolist())
                
                confirmation = recv_msg(s)
                send_time = time.time() - send_start
                self.performance_monitor.record_rtt('send_results', send_time)
                
                print(f"[TP] ✓ Results sent to Data Owner")
                
                # Stop monitoring and print summary
                self.performance_monitor.stop_monitoring()
                
                print("\n" + "="*80)
                print("[TP] CLUSTERING COMPLETE")
                print("="*80)
                
                # Print performance summary
                stats = self.performance_monitor.print_summary()
                
                # Save performance metrics
                self._save_performance_metrics(stats, output_prefix)
                
                print("="*80 + "\n")
        
        except ConnectionRefusedError:
            print("[TP] ERROR: Cannot connect to Data Owner")
            print("[TP] Make sure DO_bgv_1_10_chunked.py is running first")
        except Exception as e:
            print(f"\n[TP] ERROR: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.performance_monitor.stop_monitoring()
    
    def _save_performance_metrics(self, stats, output_prefix):
        """Save performance metrics to CSV"""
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


if __name__ == "__main__":
    print("\n" + "="*80)
    print("BGV THIRD PARTY - WITH CENTROID UPDATE PROTOCOL & PERFORMANCE MONITORING")
    print("="*80)
    
    OUTPUT_PREFIX = 'bgv_results/3p_bgv_4618'
    
    try:
        party = SecureBGVThirdParty()
        party.start_client(max_iterations=10, output_prefix=OUTPUT_PREFIX)
        print("\n[TP] Third Party shutdown complete.")
    except Exception as e:
        print(f"\n[TP] ERROR: {e}")
        import traceback
        traceback.print_exc()