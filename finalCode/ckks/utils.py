# utils.py - Updated for Large Encrypted Datasets
# Uses 64-bit length prefix to handle messages > 4GB

import socket
import pickle
import struct

HOST = 'localhost'
PORT = 12345

def send_msg(sock, msg):
    """
    Packs a message (using pickle) and sends it with an 8-byte (64-bit) length prefix.
    
    Changed from '>I' (32-bit, max 4GB) to '>Q' (64-bit, max 16EB)
    This allows sending large encrypted datasets.
    """
    msg_pickle = pickle.dumps(msg)
    msg_len = len(msg_pickle)
    
    # Use '>Q' for 64-bit unsigned integer (up to 2^64 - 1 bytes)
    sock.sendall(struct.pack('>Q', msg_len))
    sock.sendall(msg_pickle)
    
    # Debug info for large messages
    if msg_len > 1_000_000_000:  # > 1GB
        print(f"[UTILS] Sending large message: {msg_len / 1_000_000_000:.2f} GB")

def recv_msg(sock):
    """
    Receives a message with an 8-byte (64-bit) length prefix and unpacks it.
    
    Changed from '>I' (32-bit) to '>Q' (64-bit) to match send_msg.
    """
    # Read message length (8 bytes for 64-bit)
    msg_len_bytes = sock.recv(8)
    if not msg_len_bytes:
        return None
    
    msg_len = struct.unpack('>Q', msg_len_bytes)[0]
    
    # Debug info for large messages
    if msg_len > 1_000_000_000:  # > 1GB
        print(f"[UTILS] Receiving large message: {msg_len / 1_000_000_000:.2f} GB")
    
    # Read the message data in chunks for efficiency
    data = b''
    chunk_size = 8192  # 8KB chunks
    
    while len(data) < msg_len:
        remaining = msg_len - len(data)
        to_read = min(chunk_size, remaining)
        packet = sock.recv(to_read)
        if not packet:
            return None
        data += packet
        
    return pickle.loads(data)