import subprocess
import os
import re
import pickle
import numpy as np
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_single_experiment(noise, seed, env_id, total_timesteps):
    log_name = f"log_{env_id}_noise{noise}_seed{seed}.txt"
    print(f"[START] env={env_id}, noise={noise}, seed={seed} (logging to {log_name})")
    
    python_path = "/opt/anaconda3/envs/rewarddecomp/bin/python"
    
    # 1. Train
    train_cmd = [
        python_path, "main_ppo.py",
        "--env_id", env_id,
        "--total_timesteps", str(total_timesteps),
        "--seed", str(seed),
        "--noise_level", str(noise)
    ]
    
    model_file_path = None
    with open(log_name, "w") as log_file:
        process = subprocess.Popen(train_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log_file.write(line)
            # Try to extract model path from output
            if "Model saved to " in line:
                match = re.search(r"Model saved to (.*\.rl_model)", line)
                if match:
                    model_file_path = match.group(1)
        process.wait()

    if process.returncode != 0:
        print(f"[FAILED] env={env_id}, noise={noise}, seed={seed} with return code {process.returncode}")
        return noise, seed, None

    if model_file_path and os.path.exists(model_file_path):
        model_dir = os.path.dirname(model_file_path)
        # 2. Evaluate
        print(f"[EVAL] env={env_id}, noise={noise}, seed={seed} at {model_dir}")
        eval_cmd = [
            python_path, "eval_morl.py",
            "--env_id", env_id,
            "--model_path", model_dir,
            "--reward_size", "2",
            "--results_dir", model_dir
        ]
        with open(log_name, "a") as log_file:
            log_file.write("\n\n--- EVALUATION ---\n\n")
            subprocess.run(eval_cmd, stdout=log_file, stderr=subprocess.STDOUT)
        
        # Load the collected metrics
        eval_pkl = f"{model_dir}/eval_results_{env_id}.pkl"
        if os.path.exists(eval_pkl):
            try:
                with open(eval_pkl, "rb") as f:
                    data = pickle.load(f)
                    metrics = {
                        "hv": data.get("hypervolume"),
                        "sp": data.get("sparsity"),
                        "eu": data.get("expected_utility")
                    }
                    print(f"[DONE] env={env_id}, noise={noise}, seed={seed} | HV: {metrics['hv']:.2f}, SP: {metrics['sp']:.2f}, EU: {metrics['eu']:.2f}")
                    return noise, seed, metrics
            except Exception as e:
                print(f"[ERROR] Could not load pickle for env={env_id}, noise={noise}, seed={seed}: {e}")
        else:
            print(f"[MISSING] Could not find eval results file for env={env_id}, noise={noise}, seed={seed}")
        
    return noise, seed, None

def main():
    noise_levels = [0.01, 0.1, 1.0, 10.0]
    seeds = [0, 1, 2, 3, 4]
    env_id = "mo-ant-2obj-v5"
    total_timesteps = 1500000
    max_workers = 5
    
    print(f"Starting Ant sweep with {max_workers} workers...")
    
    all_results = {}
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for noise in noise_levels:
            for seed in seeds:
                futures.append(executor.submit(run_single_experiment, noise, seed, env_id, total_timesteps))
        
        for future in as_completed(futures):
            noise, seed, metrics = future.result()
            if metrics:
                if noise not in all_results:
                    all_results[noise] = []
                all_results[noise].append(metrics)
            
    # Final Table
    print(f"\n\n{'='*65}")
    print(f"Results for {env_id}")
    print(f"{'Noise':<10} | {'HV (Mean ± Std)':<20} | {'SP (Mean ± Std)':<20} | {'EU (Mean ± Std)':<20}")
    print(f"{'-'*65}")
    
    for noise in sorted(all_results.keys()):
        hvs = [m["hv"] for m in all_results[noise]]
        sps = [m["sp"] for m in all_results[noise]]
        eus = [m["eu"] for m in all_results[noise]]
        
        print(f"{noise:<10} | {np.mean(hvs):>7.2f} ± {np.std(hvs):<10.2f} | {np.mean(sps):>7.2f} ± {np.std(sps):<10.2f} | {np.mean(eus):>7.2f} ± {np.std(eus):<10.2f}")
    
    print(f"{'='*65}")

if __name__ == "__main__":
    main()
