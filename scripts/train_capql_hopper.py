"""CAPQL training script for mo-hopper-v5."""

import numpy as np
from morl_baselines.multi_policy.capql.capql import CAPQL
from morl_baselines.common.evaluation import eval_mo
import mo_gymnasium as mo_gym
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="mo-hopper-v5")
    parser.add_argument("--total-timesteps", type=int, default=1_500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval", action="store_true", help="Run evaluation after training")
    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    env_id = args.env_id
    ref_point = np.array([-100.0, -100.0, -100.0])
    env = mo_gym.make(env_id)

    # Initialize CAPQL policy for continuous action spaces under SER framework
    policy = CAPQL(
        env=env,
        learning_rate=3e-4,
        gamma=0.99,
        num_q_nets=2,
        log=True,
        seed=args.seed,
    )

    ref_point = np.array([-100.0, -100.0, -100.0])
    env_eval = mo_gym.make(env_id)

    # Train without evaluation (eval_every=None disables eval)
    policy.train(
        total_timesteps=args.total_timesteps,
        eval_env=env_eval,
        ref_point=ref_point,
        known_pareto_front=None,
    )

    if args.eval:
        from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility
        from morl_baselines.common.weights import equally_spaced_weights
        from morl_baselines.common.evaluation import policy_evaluation_mo

        print("Running evaluation...")
        reward_dim = env_eval.unwrapped.reward_space.shape[0]

        # 1. Capture Pareto points
        eval_weights = equally_spaced_weights(reward_dim, n=21)
        points = []
        for w in eval_weights:
            _, _, _, disc_vec_return = policy_evaluation_mo(policy, env_eval, w=w, rep=5)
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
