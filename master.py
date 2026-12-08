
import socket
import json
import struct
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT = 5000
N = 600
NUM_WORKERS = 3

WORKERS = {
    1: "192.168.1.4",
    2: "192.168.1.12",
    3: "192.168.1.61"
}


def receive_exact(conn, size):
    data = b""

    while len(data) < size:
        packet = conn.recv(size - len(data))

        if not packet:
            raise ConnectionError("Worker disconnected")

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


def send_task(worker_id, worker_ip, matrix_a, matrix_b):

    print(f"Sending task to Worker {worker_id}...")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:

        client.settimeout(300)

        client.connect((worker_ip, PORT))

        task = {
            "worker_id": worker_id,
            "matrix_a": matrix_a.tolist(),
            "matrix_b": matrix_b.tolist()
        }

        send_json(client, task)

        response = receive_json(client)

        if "error" in response:
            raise RuntimeError(
                f"Worker {worker_id}: {response['error']}"
            )

        if response["worker_id"] != worker_id:
            raise RuntimeError("Incorrect worker response")

        result = np.array(response["result"])

        print(f"Received result from Worker {worker_id}")

        return worker_id, result


def main():

    if len(WORKERS) != NUM_WORKERS:
        raise ValueError("Configure exactly three workers")

    if N < NUM_WORKERS:
        raise ValueError("Matrix size must be at least 3")

    print("\nDISTRIBUTED MATRIX MULTIPLICATION")
    print("=" * 45)

    # Step 1: Generate matrices
    print(f"\nGenerating matrices of size {N} x {N}...")

    np.random.seed(42)

    A = np.random.randint(1, 10, size=(N, N))
    B = np.random.randint(1, 10, size=(N, N))

    # Step 2: Sequential multiplication
    print("\nStarting sequential multiplication...")

    start = time.perf_counter()

    sequential_result = np.matmul(A, B)

    sequential_time = time.perf_counter() - start

    print(f"Sequential time: {sequential_time:.4f} seconds")

    # Step 3: Divide matrix A into three row blocks
    print("\nDividing matrix into three blocks...")

    worker_ids = sorted(WORKERS)

    blocks = np.array_split(A, NUM_WORKERS, axis=0)

    for worker_id, block in zip(worker_ids, blocks):
        print(f"Worker {worker_id}: {block.shape}")

    # Step 4: Distribute tasks
    print("\nStarting distributed computation...")

    distributed_start = time.perf_counter()

    results = {}

    try:
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:

            futures = {}

            for worker_id, block in zip(worker_ids, blocks):

                future = executor.submit(
                    send_task,
                    worker_id,
                    WORKERS[worker_id],
                    block,
                    B
                )

                futures[future] = worker_id

            # Step 5: Collect results
            for future in as_completed(futures):

                worker_id = futures[future]

                received_id, result = future.result()

                if received_id != worker_id:
                    raise RuntimeError("Worker ID mismatch")

                if result.shape != (len(blocks[worker_id - 1]), N):
                    raise ValueError("Invalid result dimensions")

                results[worker_id] = result

        # Step 6: Combine results
        distributed_result = np.vstack(
            [results[i] for i in worker_ids]
        )

        distributed_time = (
            time.perf_counter() - distributed_start
        )

    except Exception as error:
        print(f"\nDistributed computation failed: {error}")
        print("Check worker IP addresses and network connections.")
        return

    # Step 7: Verify correctness
    print("\nVerifying results...")

    correct = np.array_equal(
        sequential_result,
        distributed_result
    )

    # Step 8: Display results
    print("\n" + "=" * 45)
    print("FINAL RESULTS")
    print("=" * 45)

    print(f"Matrix size: {N} x {N}")
    print(f"Number of workers: {NUM_WORKERS}")

    print(f"\nSequential time: {sequential_time:.4f} seconds")

    print(f"Distributed time: {distributed_time:.4f} seconds")

    print(f"\nResults match: {correct}")

    if distributed_time > 0:
        speedup = sequential_time / distributed_time

        print(f"Speedup: {speedup:.4f}x")

    print("\nFinal matrix shape:", distributed_result.shape)

    print("\nFirst 5 x 5 elements of final matrix:")

    print(distributed_result[:5, :5])

    print("\nExecution completed successfully.")


if __name__ == "__main__":
    main()
