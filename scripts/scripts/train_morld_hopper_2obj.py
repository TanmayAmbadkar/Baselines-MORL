"""MORL/D training script for mo-hopper-2obj-v5."""

import numpy as np
import numpy as np
from morl_baselines.multi_policy.morld.morld import MORLD
from morl_baselines.common.evaluation import eval_mo
import mo_gymnasium as mo_gym
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="mo-hopper-2obj-v5")
    parser.add_argument("--total-timesteps", type=int, default=1_500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval", action="store_true", help="Run evaluation after training")
    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    env = mo_gym.make(args.env_id)

    # Initialize MORLD policy
    policy = MORLD(
        env=env,
        scalarization_method="ws",
        evaluation_mode="ser",
        policy_name="MOSAC",
        policy_args={"net_arch": [256, 256]},
        gamma=0.99,
        pop_size=6,
        seed=args.seed,
        log=True,
    )

    env_eval = mo_gym.make(args.env_id)
    # Train without evaluation (eval_every=None disables eval)
    policy.train(
        total_timesteps=args.total_timesteps,
        eval_env=env_eval,
        ref_point=np.array([-100.0, -100.0]),
        known_pareto_front=None,
    )

    print(f"Training completed for {args.env_id} with MORL/D")

    if args.eval:
        from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility
        from morl_baselines.common.weights import equally_spaced_weights
        from morl_baselines.common.evaluation import policy_evaluation_mo

        print("Running evaluation...")
        reward_dim = env_eval.unwrapped.reward_space.shape[0]
        ref_point = np.array([-100.0, -100.0])

        # 1. Capture Pareto points
        points = []
        for agent in policy.archive.individuals:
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
