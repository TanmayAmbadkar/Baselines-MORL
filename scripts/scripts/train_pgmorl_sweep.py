"""Generalized PG-MORL training script."""

import numpy as np
import gymnasium as gym
import mo_gymnasium as mo_gym
from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL
import argparse
import torch as th
import os
os.environ["WANDB_MODE"] = "disabled"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True, help="Environment ID")
    parser.add_argument("--total-timesteps", type=int, default=1_500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps-per-iteration", type=int, default=1024, help="PPO steps per iteration (batch size = num_envs * steps_per_iteration)")
    parser.add_argument("--warmup-iterations", type=int, default=40, help="Number of warmup iterations")
    parser.add_argument("--delta-weight", type=float, default=0.2, help="Delta weight for generating candidate weights")
    parser.add_argument("--min-weight", type=float, default=0.0, help="Minimum weight for objective sampling")
    parser.add_argument("--max-weight", type=float, default=1.0, help="Maximum weight for objective sampling")
    parser.add_argument("--eval", action="store_true", help="Run evaluation after training")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[64, 64], help="Network architecture (e.g. 256 256)")
    return parser.parse_args()

def main():
    args = parse_args()

    np.random.seed(args.seed)
    env_id = args.env_id

    # Create dummy env to get reward dimension
    dummy_env = mo_gym.make(env_id)
    reward_dim = dummy_env.unwrapped.reward_space.shape[0]
    dummy_env.close()

    print(f"Detected reward dimension: {reward_dim} for {env_id}")

    # Set origin and ref_point based on reward dimension
    origin = np.zeros(reward_dim)
    ref_point = np.array([-100.0] * reward_dim)

    # Initialize PGMORL policy
    algo = PGMORL(
        env_id=env_id,
        num_envs=args.num_envs,
        pop_size=args.pop_size,
        steps_per_iteration=args.steps_per_iteration,
        warmup_iterations=args.warmup_iterations,
        evolutionary_iterations=10,
        num_weight_candidates=7,
        min_weight=args.min_weight,
        max_weight=args.max_weight,
        delta_weight=args.delta_weight,
        origin=origin,
        net_arch=args.net_arch,
        gamma=0.99,
        log=False,
        seed=args.seed,
    )
    
    # Strictly enforce logstd as requested (Hopper 0.0, others -1.0, learnable)
    logstd_val = 0.0 if "hopper" in env_id.lower() else -1.0
    print(f"Initializing {env_id} actor_logstd to {logstd_val} (learnable)")

    for agent in algo.agents:
        if hasattr(agent.networks, "actor_logstd"):
            agent.networks.actor_logstd.data.fill_(logstd_val)
            agent.networks.actor_logstd.requires_grad = True # Allow learning
    
    # Also enforce for the population networks (base networks used for copies)
    for network in algo.networks:
        network.actor_logstd.data.fill_(logstd_val)
        network.actor_logstd.requires_grad = True # Allow learning

    env_eval = mo_gym.make(env_id)
    
    # Train
    algo.train(
        total_timesteps=args.total_timesteps,
        eval_env=env_eval,
        ref_point=ref_point,
    )

    print(f"Training completed for {env_id} with PGMORL")

    if args.eval:
        from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility
        from morl_baselines.common.weights import equally_spaced_weights
        from morl_baselines.common.evaluation import policy_evaluation_mo

        print("Running final evaluation...")
        # Capture Pareto points from the archive
        points = []
        for agent in algo.archive.individuals:
            _, _, _, disc_vec_return = policy_evaluation_mo(agent, env_eval, w=np.ones(reward_dim), rep=5)
            points.append(disc_vec_return)

        points = np.array(points)
        if len(points) > 0:
            hv = hypervolume(ref_point, points)
            sp = sparsity(points)
            eu = expected_utility(points, weights_set=equally_spaced_weights(reward_dim, n=100))

            print(f"Evaluation results for {args.env_id}:")
            print(f"Hypervolume: {hv:.4f}")
            print(f"Sparsity: {sp:.4f}")
            print(f"Expected Utility: {eu:.4f}")
        else:
            print("No points found in archive to evaluate.")

    env_eval.close()

if __name__ == "__main__":
    main()
