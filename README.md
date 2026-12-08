# Distributed Matrix Multiplication

## 1. Project Overview

This project implements matrix multiplication using distributed computing.

A large matrix multiplication task is divided into smaller row-wise
computational tasks and distributed among three worker nodes.

A Master Node coordinates the workers using TCP socket communication.
Each worker independently performs matrix multiplication and sends
its result back to the Master Node.

The Master Node combines the partial results to generate the final
matrix.

## 2. Architecture

The system follows the Master-Worker architecture.

- Master Node: Generates matrices, divides tasks, distributes work
  and collects results.
- Worker Nodes: Receive matrix blocks, perform multiplication
  and return results.

Total computers: 4
- 1 Master Node
- 3 Worker Nodes

## 3. Technologies Used

- Python 3
- NumPy
- TCP Socket Programming
- JSON
- ThreadPoolExecutor

## 4. Working Principle

1. Master generates two N x N matrices.
2. Matrix A is divided into three row blocks.
3. Each worker receives one block of A and the complete matrix B.
4. Workers independently calculate their assigned multiplication.
5. Workers send their partial results to the Master.
6. Master combines the partial results.
7. The final result is compared with sequential multiplication.

## 5. Project Structure

distributed-matrix-multiplication/
- master.py
- worker.py
- requirements.txt
- README.md

## 6. Installation

Install Python 3 on all computers.

Install the required dependency:

```bash
pip install -r requirements.txt
```

## 7. Network Configuration

Connect all four computers to the same Wi-Fi network.

Find the IP addresses of the three worker computers:

```bash
hostname -I
ip route get 1.1.1.1
```

Update the WORKERS dictionary in master.py with
the actual worker IP addresses.

The communication port is 5000.

If UFW is enabled on worker computers:

```bash
sudo ufw allow 5000/tcp
```

## 8. Execution

### Step 1: Start Worker Nodes

Run the following command on each of the three worker computers:

```bash
python3 worker.py
```

### Step 2: Start Master Node

On the Master computer, execute:

```bash
python3 master.py
```

The Master distributes the computation among the
three workers and displays the final result.

## 9. Performance Evaluation

The project compares:

- Sequential matrix multiplication time.
- Distributed matrix multiplication time.
- Correctness of the results.
- Speedup achieved.

Speedup is calculated as:

Speedup = Sequential Execution Time /
          Distributed Execution Time

## 10. Conclusion

This project demonstrates distributed matrix multiplication
using the Master-Worker architecture.

It demonstrates task decomposition, parallel execution,
message passing, network communication and result aggregation.

The implementation also compares sequential and distributed
execution to evaluate the performance of distributed computing.


## Limitations

1. The Master Node acts as a central coordinator
   and represents a Single Point of Failure.

2. If the Master Node fails, the computation
   cannot be completed.

3. Network communication introduces overhead.

4. The system requires all worker nodes to be
   reachable during task execution.