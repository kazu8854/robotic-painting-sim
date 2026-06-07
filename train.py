"""Train a paint roller policy using PPO (via skrl or rsl_rl).

Usage:
    # headless (fast, RTX 4060 friendly)
    python train.py --num_envs=64 --headless

    # with viewer
    python train.py --num_envs=16
"""

import argparse
import sys
import os

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaacsim import SimulationApp

def main():
    parser = argparse.ArgumentParser(description="Train Paint Roller RL Policy")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max_iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Launch sim
    simulation_app = SimulationApp({"headless": args.headless})

    # Set asset root (required for downloading robot USD files from AWS)
    import carb
    carb.settings.get_settings().set(
        "/persistent/isaac/asset_root/cloud",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
    )

    import torch
    import gymnasium as gym

    # Register our environment
    import tasks.paint_roller.register  # noqa: F401

    from tasks.paint_roller import PaintRollerEnvCfg

    # Override num_envs
    cfg = PaintRollerEnvCfg()
    cfg.scene.num_envs = args.num_envs

    # Create environment
    env = gym.make("Isaac-PaintRoller-Direct-v0", cfg=cfg)

    print("=" * 60)
    print("Paint Roller RL Training")
    print(f"  Environments: {args.num_envs}")
    print(f"  Headless: {args.headless}")
    print(f"  Max iterations: {args.max_iterations}")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    print("=" * 60)

    # --- Training with skrl (PPO) ---
    try:
        from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
        from skrl.envs.wrappers.torch import wrap_env
        from skrl.memories.torch import RandomMemory
        from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
        from skrl.trainers.torch import SequentialTrainer

        # Wrap environment
        env = wrap_env(env)

        # Define models
        class Policy(GaussianMixin, Model):
            def __init__(self, observation_space, action_space, device, **kwargs):
                Model.__init__(self, observation_space, action_space, device)
                GaussianMixin.__init__(self, min_log_std=-20, max_log_std=2)
                self.net = torch.nn.Sequential(
                    torch.nn.Linear(self.num_observations, 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 128),
                    torch.nn.ELU(),
                    torch.nn.Linear(128, self.num_actions),
                )
                self.log_std_parameter = torch.nn.Parameter(torch.zeros(self.num_actions))

            def compute(self, inputs, role):
                return self.net(inputs["states"]), self.log_std_parameter, {}

        class Value(DeterministicMixin, Model):
            def __init__(self, observation_space, action_space, device, **kwargs):
                Model.__init__(self, observation_space, action_space, device)
                DeterministicMixin.__init__(self)
                self.net = torch.nn.Sequential(
                    torch.nn.Linear(self.num_observations, 256),
                    torch.nn.ELU(),
                    torch.nn.Linear(256, 128),
                    torch.nn.ELU(),
                    torch.nn.Linear(128, 1),
                )

            def compute(self, inputs, role):
                return self.net(inputs["states"]), {}

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Instantiate models
        models = {
            "policy": Policy(env.observation_space, env.action_space, device),
            "value": Value(env.observation_space, env.action_space, device),
        }

        # Memory
        memory = RandomMemory(memory_size=24, num_envs=args.num_envs, device=device)

        # PPO config
        cfg_ppo = PPO_DEFAULT_CONFIG.copy()
        cfg_ppo["rollouts"] = 24
        cfg_ppo["learning_epochs"] = 5
        cfg_ppo["mini_batches"] = 4
        cfg_ppo["discount_factor"] = 0.99
        cfg_ppo["lambda"] = 0.95
        cfg_ppo["learning_rate"] = 3e-4
        cfg_ppo["random_timesteps"] = 0
        cfg_ppo["learning_starts"] = 0
        cfg_ppo["grad_norm_clip"] = 1.0
        cfg_ppo["entropy_loss_scale"] = 0.01

        # Agent
        agent = PPO(
            models=models,
            memory=memory,
            cfg=cfg_ppo,
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=device,
        )

        # Trainer
        trainer = SequentialTrainer(
            env=env,
            agents=agent,
            cfg={"timesteps": args.max_iterations * 24 * args.num_envs},
        )

        print("\nStarting PPO training with skrl...")
        trainer.train()

        # Save model
        agent.save("paint_roller_policy.pt")
        print("\nModel saved: paint_roller_policy.pt")

    except ImportError:
        print("\nskrl not installed. Running random agent for testing...")
        print("Install with: pip install skrl")
        print("\nRunning random actions for 500 steps...")

        obs, info = env.reset()
        for step in range(500):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if step % 50 == 0:
                print(f"  Step {step}: reward={reward.mean():.4f}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
