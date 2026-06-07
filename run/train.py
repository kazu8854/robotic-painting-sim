"""Train paint roller policy using PPO (skrl 2.1.0).

Usage:
    python train.py --headless --max_iterations=300
    python train.py --headless --num_envs=256 --max_iterations=500
    python train.py --num_envs=16  # with GUI
"""
import argparse, sys, os
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaacsim import SimulationApp

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max_iterations", type=int, default=300)
    args = parser.parse_args()

    app = SimulationApp({"headless": args.headless})

    import carb
    carb.settings.get_settings().set(
        "/persistent/isaac/asset_root/cloud",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
    )

    import torch
    import gymnasium as gym
    import tasks.paint_roller.register  # noqa

    from tasks.paint_roller import PaintRollerSimpleCfg

    cfg = PaintRollerSimpleCfg()
    cfg.scene.num_envs = args.num_envs

    env = gym.make("Isaac-PaintRoller-Simple-v0", cfg=cfg)

    print("=" * 50)
    print(f"Paint Roller Simple - Training")
    print(f"  Envs: {args.num_envs}, Iterations: {args.max_iterations}")
    print(f"  Obs: {env.observation_space}, Act: {env.action_space}")
    print("=" * 50)

    from skrl.agents.torch.ppo import PPO
    from skrl.envs.wrappers.torch import wrap_env
    from skrl.memories.torch import RandomMemory
    from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
    from skrl.trainers.torch import SequentialTrainer

    env = wrap_env(env)
    device = "cuda:0"

    class Policy(GaussianMixin, Model):
        def __init__(self, observation_space, action_space, device, **kwargs):
            Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
            GaussianMixin.__init__(self, min_log_std=-5, max_log_std=1)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(self.num_observations, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 64),
                torch.nn.ELU(),
                torch.nn.Linear(64, self.num_actions),
            )
            self.log_std_parameter = torch.nn.Parameter(torch.zeros(self.num_actions))

        def compute(self, inputs, role):
            return self.net(inputs["observations"]), {"log_std": self.log_std_parameter}

    class Value(DeterministicMixin, Model):
        def __init__(self, observation_space, action_space, device, **kwargs):
            Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
            DeterministicMixin.__init__(self)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(self.num_observations, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 64),
                torch.nn.ELU(),
                torch.nn.Linear(64, 1),
            )

        def compute(self, inputs, role):
            return self.net(inputs["observations"]), {}

    models = {
        "policy": Policy(env.observation_space, env.action_space, device),
        "value": Value(env.observation_space, env.action_space, device),
    }
    memory = RandomMemory(memory_size=32, num_envs=args.num_envs, device=device)

    cfg_ppo = {
        "rollouts": 32,
        "learning_epochs": 4,
        "mini_batches": 4,
        "discount_factor": 0.99,
        "gae_lambda": 0.95,
        "learning_rate": 1e-3,
        "grad_norm_clip": 1.0,
        "entropy_loss_scale": 0.005,
        "learning_starts": 0,
    }

    agent = PPO(
        models=models, memory=memory, cfg=cfg_ppo,
        observation_space=env.observation_space,
        action_space=env.action_space, device=device,
    )

    trainer = SequentialTrainer(
        env=env, agents=agent,
        cfg={"timesteps": args.max_iterations * 32 * args.num_envs},
    )

    print("\nStarting PPO training...", flush=True)
    trainer.train()

    # Save
    os.makedirs("checkpoints", exist_ok=True)
    agent.save("checkpoints/paint_roller_trained.pt")
    print("\nSaved: checkpoints/paint_roller_trained.pt", flush=True)

    env.close()
    app.close()

if __name__ == "__main__":
    main()
