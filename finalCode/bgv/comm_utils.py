# comm_utils.py - 64-bit socket communication with progress tracking

import socket
import pickle
import struct
import sys

HOST = 'localhost'
PORT = 12345

def send_msg(sock, msg):
    """Send message with 64-bit length prefix"""
    try:
        msg_pickle = pickle.dumps(msg)
        msg_len = len(msg_pickle)
        
        # Use 64-bit length prefix ('>Q' instead of '>I')
        sock.sendall(struct.pack('>Q', msg_len))
        sock.sendall(msg_pickle)
        
        # Progress for large messages
        if msg_len > 10_000_000:  # > 10 MB
            print(f"[SEND] Sent {msg_len / 1_000_000:.1f} MB", file=sys.stderr)
        
        return True
        
    except Exception as e:
        print(f"[SEND ERROR] {e}", file=sys.stderr)
        raise


def recv_msg(sock, timeout=600):
    """Receive message with 64-bit length prefix"""
    try:
        sock.settimeout(timeout)
        
        # Receive 8-byte length header (64-bit)
        raw_msglen = b''
        while len(raw_msglen) < 8:
            chunk = sock.recv(8 - len(raw_msglen))
            if chunk == b'':
                return None
            raw_msglen += chunk
        
        msg_len = struct.unpack('>Q', raw_msglen)[0]
        
        # Progress for large messages
        if msg_len > 10_000_000:
            print(f"[RECV] Expecting {msg_len / 1_000_000:.1f} MB...", file=sys.stderr)
        
        # Receive data in chunks
        data = b''
        chunk_size = 65536  # 64 KB
        
        while len(data) < msg_len:
            remaining = msg_len - len(data)
            to_read = min(chunk_size, remaining)
            chunk = sock.recv(to_read)
            
            if chunk == b'':
                print(f"[RECV ERROR] Connection closed", file=sys.stderr)
                return None
            
            data += chunk
            
            # Progress every 100 MB
            if msg_len > 10_000_000 and len(data) % 100_000_000 < chunk_size:
                progress = len(data) / msg_len * 100
                print(f"[RECV] {len(data) / 1_000_000:.0f} MB / {msg_len / 1_000_000:.0f} MB ({progress:.1f}%)", 
                      file=sys.stderr)
        
        if msg_len > 10_000_000:
            print(f"[RECV] ✓ Received {len(data) / 1_000_000:.1f} MB", file=sys.stderr)
        
        return pickle.loads(data)
        
    except socket.timeout:
        print(f"[RECV ERROR] Timeout after {timeout}s", file=sys.stderr)
        return None
    except Exception as e:
        print(f"[RECV ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return None