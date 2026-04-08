"""PGMORL training script for mo-hopper-2obj-v5."""

import numpy as np
import torch as th
from morl_baselines.multi_policy.pgmorl.pgmorl import PGMORL
from morl_baselines.common.evaluation import eval_mo
import mo_gymnasium as mo_gym
import argparse
import morl_baselines.common.evaluation

# Monkey-patch to suppress "Episode infos" prints but keep wandb logging
original_log_episode_info = morl_baselines.common.evaluation.log_episode_info
def log_episode_info_silent(info, scalarization, weights, global_timestep, id=None, verbose=False):
    return original_log_episode_info(info, scalarization, weights, global_timestep, id, verbose)
morl_baselines.common.evaluation.log_episode_info = log_episode_info_silent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="mo-hopper-2obj-v5")
    parser.add_argument("--total-timesteps", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval", action="store_true", help="Run evaluation after training")
    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    env_id = args.env_id
    ref_point = np.array([-100.0, -100.0])

    # Initialize PGMORL policy
    algo = PGMORL(
        env_id=env_id,
        num_envs=4,
        pop_size=6,
        warmup_iterations=40,
        evolutionary_iterations=10,
        num_weight_candidates=7,
        origin=np.zeros(2),
        gamma=0.99,
        log=True,
    )

    # Set logstd to -1 as requested
    for network in algo.networks:
        network.actor_logstd.data.fill_(-1.0)

    env_eval = mo_gym.make(env_id)
    # Train without evaluation (eval_every=None disables eval)
    algo.train(
        total_timesteps=args.total_timesteps,
        eval_env=env_eval,
        ref_point=ref_point,
        known_pareto_front=None,
    )

    print(f"Training completed for {env_id} with PGMORL")

    if args.eval:
        from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility
        from morl_baselines.common.weights import equally_spaced_weights
        from morl_baselines.common.evaluation import policy_evaluation_mo

        print("Running evaluation...")
        reward_dim = env_eval.unwrapped.reward_space.shape[0]

        # 1. Capture Pareto points
        points = []
        for agent in algo.archive.individuals:
            _, _, _, disc_vec_return = policy_evaluation_mo(agent, env_eval, w=np.ones(reward_dim), rep=5)
            points.append(disc_vec_return)

        # 2. Compute metrics
        points = np.array(points)
        hv = hypervolume(ref_point, points)
        sp = sparsity(points)
        eu = expected_utility(points, weights_set=equally_spaced_weights(reward_dim, n=100))

        print(f"Evaluation results for {args.env_id}:")
        print(f"Hypervolume: {hv:.4f}")
        print(f"Sparsity: {sp:.4f}")
        print(f"Expected Utility: {eu:.4f}")


if __name__ == "__main__":
    main()
