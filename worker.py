
import socket
import json
import struct
import numpy as np
from threading import Thread

HOST = "0.0.0.0"
PORT = 5000


def receive_exact(conn, size):
    data = b""

    while len(data) < size:
        packet = conn.recv(size - len(data))

        if not packet:
            raise ConnectionError("Connection closed")

        data += packet

    return data


def receive_json(conn):
    header = receive_exact(conn, 8)
    message_size = struct.unpack("!Q", header)[0]

    data = receive_exact(conn, message_size)

    return json.loads(data.decode("utf-8"))


def send_json(conn, message):
    data = json.dumps(message).encode("utf-8")

    header = struct.pack("!Q", len(data))
    conn.sendall(header + data)


def handle_client(conn, address):
    try:
        print(f"\nConnected to Master: {address}")

        task = receive_json(conn)

        worker_id = task["worker_id"]

        matrix_a = np.array(task["matrix_a"])
        matrix_b = np.array(task["matrix_b"])

        print(f"Worker {worker_id}: Task received")
        print(f"Matrix A block: {matrix_a.shape}")
        print(f"Matrix B: {matrix_b.shape}")

        # Perform matrix multiplication
        result = np.matmul(matrix_a, matrix_b)

        response = {
            "worker_id": worker_id,
            "result": result.tolist()
        }

        send_json(conn, response)

        print(f"Worker {worker_id}: Computation completed")
        print("Result successfully sent to Master")

    except Exception as error:
        print(f"Worker error: {error}")

        try:
            send_json(conn, {"error": str(error)})
        except Exception:
            pass

    finally:
        conn.close()


def start_worker():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    server.bind((HOST, PORT))
    server.listen(5)

    print("=" * 40)
    print("DISTRIBUTED MATRIX MULTIPLICATION")
    print("Worker server started")
    print(f"Listening on port {PORT}")
    print("=" * 40)

    while True:
        conn, address = server.accept()

        # Handle each incoming connection in a separate thread
        thread = Thread(
            target=handle_client,
            args=(conn, address),
            daemon=True
        )

        thread.start()


if __name__ == "__main__":
    start_worker()
