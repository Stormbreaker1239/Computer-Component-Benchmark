# Importing all the required libraries 
import torch
import time
import os
import pynvml 
import psutil
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt


# Global Variables
results_data = {"cpu": 0.0, "gpu": 0.0, "ram": 0.0, "npu": 0.0}
history = {"cpu_time": [], "cpu_util": [], "gpu_time": [], "gpu_temp": []}

def clear():
    os.system('cls' if os.name == 'nt' else 'clear')

# --- RAM TEST LOGIC ---
def run_ram_test(duration):
    print(f"Allocating RAM buffers for {duration}s test...")
    size = 200 * 1024 * 1024 
    data = np.random.bytes(size)
    start_time = time.time()
    count = 0
    while time.time() - start_time < duration:
        _ = np.frombuffer(data, dtype=np.uint8).copy()
        count += 1
        
        elapsed = time.time() - start_time
        if count % 10 == 0: 
            clear()
            print(f"=== RAM THROUGHPUT TEST ===")
            print(f"Progress: {int((elapsed/duration)*100)}%")
            print(f"Time Left: {int(duration - elapsed)}s")
            print("-" * 40)
    
    total_gb = (count * size) / (1024**3)
    speed_gb_s = total_gb / duration
    results_data["ram"] = speed_gb_s
    return speed_gb_s

# --- NPU TEST LOGIC ---
def run_npu_test():
    return "NPU testing not implemented yet."

def cpu_work_unit(results_queue, duration):
    start = time.time()
    count = 0
    size = 1024 
    while time.time() - start < duration:
        a = np.random.rand(size, size).astype(np.float32)
        b = np.random.rand(size, size).astype(np.float32)
        np.dot(a, b)
        count += 1
    results_queue.put(count)

def run_cpu_test(duration):
    cores = mp.cpu_count()
    print(f"Spawning {cores} worker processes...")
    queues = [mp.Queue() for _ in range(cores)]
    processes = [mp.Process(target=cpu_work_unit, args=(queues[i], duration)) for i in range(cores)]
    
    start_time = time.time()
    for p in processes: p.start()
    
    while (time.time() - start_time) < duration:
        usage = psutil.cpu_percent(interval=0.5)
        # Tracking for graphs
        history["cpu_time"].append(time.time() - start_time)
        history["cpu_util"].append(usage)
        
        clear()
        print(f"=== CPU STRESS TEST: {cores} THREADS ===")
        print(f"Overall Usage: {usage}%")
        print(f"Time Left:     {max(0,int(duration - (time.time() - start_time)))}s")
        print("-" * 40)

    for p in processes: p.join()
    total_iterations = 0
    for q in queues:
        total_iterations += q.get()

    total_ops = total_iterations * (2 * (1024 ** 3))
    avg_tflops = (total_ops / duration) / 1e12
    results_data["cpu"] = avg_tflops
    return avg_tflops, total_iterations

def run_gpu_test(device_id, handle, duration, mode="FP16"):
    device = torch.device(f"cuda:{device_id}")
    dtype = torch.float16 if mode == "FP16" else torch.float32
    size = 4096
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)
    
    start_time = time.time()
    count = 0
    while time.time() - start_time < duration:
        for _ in range(20): torch.matmul(a, b)
        torch.cuda.synchronize()
        count += 20
        
        clear()
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        
        # Track separately to avoid dimension mismatch
        history["gpu_time"].append(time.time() - start_time)
        history["gpu_temp"].append(temp)

        print(f"=== GPU TEST ({mode}) ===")
        print(f"Temp: {temp}°C")
        print(f"Time Left: {int(duration - (time.time()-start_time))}s")
        print("-" * 40)
        
    avg_tflops = (count * (2 * (size ** 3)) / duration) / 1e12
    results_data["gpu"] = avg_tflops
    return avg_tflops

def show_final_summary():
    clear()
    print("="*50)
    print("             FINAL BENCHMARK REPORT             ")
    print("="*50)
    if results_data["cpu"] > 0:
        print(f"CPU Performance: {results_data['cpu']:.4f} TFLOPS")
        print(f"  > OS Tasks:    {results_data['cpu'] * 1000:.0f} Million / 0.1s")
    if results_data["gpu"] > 0:
        print(f"GPU Performance: {results_data['gpu']:.4f} TFLOPS")
    if results_data["ram"] > 0:
        print(f"RAM Throughput:  {results_data['ram']:.2f} GB/s")
    print("-" * 50)

def generate_graphs():
    # FIX 2: ALIGNED DATA PLOTTING
    # We use subplots to handle different timelines for CPU and GPU
    fig, ax1 = plt.subplots(figsize=(10, 6))
    plt.style.use('dark_background')
    
    if history["cpu_util"]:
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('CPU Usage %', color='cyan')
        ax1.plot(history["cpu_time"], history["cpu_util"], color='cyan', label="CPU Load")
        ax1.tick_params(axis='y', labelcolor='cyan')

    if history["gpu_temp"]:
        ax2 = ax1.twinx() # Create a second y-axis for temperature
        ax2.set_ylabel('GPU Temp (°C)', color='orange')
        ax2.plot(history["gpu_time"], history["gpu_temp"], color='orange', label="GPU Temp")
        ax2.tick_params(axis='y', labelcolor='orange')

    plt.title("Hardware Stress Analysis")
    fig.tight_layout()
    plt.grid(alpha=0.2)
    plt.show()

def calculate_balance():
    cpu, gpu = results_data["cpu"], results_data["gpu"]
    if cpu == 0 or gpu == 0: return
    ratio = gpu / cpu
    print(f"\nBALANCE SCORE: {ratio:.1f}x (GPU vs CPU)")
    if ratio > 35: print("RESULT: GPU Heavy (Possible CPU Bottleneck or Thermal Throttling), this message on fp16 mode is normal")
    elif 15 <= ratio <= 35: print("RESULT: Perfect Match (Well Balanced)")
    else: print("RESULT: CPU Heavy (GPU is the limiting factor)")

def cooldown():
    print("Standby for cooldown...")
    for x in range(3):
        print(f"Continuing in {3-x}s...")
        time.sleep(1)
    clear()

def main():
    clear()
    print("--- SYSTEM PERFORMANCE TESTER ---")
    print("[1] CPU | [2] GPU | [3] RAM | [4] NPU")
    print("[5] CPU+GPU | [6] ALL (CPU+GPU+RAM) | [7] GPU+RAM+NPU")
    
    choice = input("\nSelect Test Mode: ")
    test_time = int(input("Seconds (default 20): ") or 20)

    run_cpu = choice in ["1", "5", "6"]
    run_gpu = choice in ["2", "5", "6", "7"]
    run_ram = choice in ["3", "6", "7"]
    run_npu = choice in ["4", "7"]

    if run_cpu:
        speed, iters = run_cpu_test(test_time)
        print(f"Done {iters} processes in {test_time}s")
        cooldown()

    if run_gpu:
        pynvml.nvmlInit()
        print("\nAvailable GPUs:")
        for i in range(torch.cuda.device_count()):
            print(f" [{i}] {torch.cuda.get_device_name(i)}")
        gid = int(input("Select GPU ID: ") or 0)
        handle = pynvml.nvmlDeviceGetHandleByIndex(gid)
        mode = input("Precision [1] FP16 [2] FP32: ")
        mode_str = "FP16" if mode == "1" else "FP32"
        run_gpu_test(gid, handle, test_time, mode_str)
        cooldown()
        pynvml.nvmlShutdown()

    if run_ram:
        run_ram_test(test_time)
        cooldown()


    if run_npu:
        run_npu_test()

    show_final_summary()
    calculate_balance()

    if input("\nShow Performance Graphs? (y/n): ").lower() == 'y':
        generate_graphs()

    input("\nBenchmark Suite Complete. Press Enter to Exit...")

if __name__ == "__main__":
    main()