"""Side-by-side comparison: random vs trained policy.

Left 2 envs: random actions (untrained)
Right 2 envs: loaded trained policy

Usage:
    python compare_demo.py
    python compare_demo.py --record          # save mp4
    python compare_demo.py --record --headless  # record without GUI
"""
import sys, os, argparse
sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--record", action="store_true", help="Save mp4 video")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--output", default="compare_demo.mp4", help="Output video path")
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--steps", type=int, default=3000)
args = parser.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless, "width": 1440, "height": 810})

import carb
carb.settings.get_settings().set(
    "/persistent/isaac/asset_root/cloud",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
)

import torch
import gymnasium as gym
from omni.isaac.core.utils.viewports import set_camera_view

import tasks.paint_roller.register  # noqa
from tasks.paint_roller import PaintRollerSimpleCfg

cfg = PaintRollerSimpleCfg()
cfg.scene.num_envs = 4

env = gym.make("Isaac-PaintRoller-Simple-v0", cfg=cfg)

# Camera: side view, slightly elevated, all 4 envs visible
set_camera_view(eye=[2.0, 4.0, 2.5], target=[2.0, 1.5, 0.7])

# Try to load trained policy
trained_policy = None
checkpoint_path = "checkpoints/paint_roller_trained.pt"
if os.path.exists(checkpoint_path):
    from skrl.models.torch import GaussianMixin, Model
    import gymnasium

    # Create spaces matching the trained model (obs=16, act=3)
    obs_space = gymnasium.spaces.Box(low=-float("inf"), high=float("inf"), shape=(16,))
    act_space = gymnasium.spaces.Box(low=-float("inf"), high=float("inf"), shape=(3,))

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

    trained_policy = Policy(obs_space, act_space, "cuda:0")
    checkpoint = torch.load(checkpoint_path, map_location="cuda:0")
    if "policy" in checkpoint:
        trained_policy.load_state_dict(checkpoint["policy"])
    else:
        trained_policy.load_state_dict(checkpoint)
    trained_policy.to("cuda:0")
    trained_policy.eval()
    print("Loaded trained policy!", flush=True)
else:
    print(f"No checkpoint found at {checkpoint_path}. All envs will use random actions.", flush=True)
    print("Run train.py first to get a trained model.", flush=True)

print("\nComparison running:", flush=True)
print("  Env 0-1: RANDOM (untrained)", flush=True)
print("  Env 2-3: TRAINED (if checkpoint exists)", flush=True)
if args.record:
    print(f"  Recording to: {args.output}", flush=True)

# Video recording setup
video_writer = None
if args.record:
    import numpy as np
    try:
        import cv2
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(args.output, fourcc, args.fps, (1440, 810))
        print("  Video writer initialized (OpenCV)", flush=True)
    except ImportError:
        print("  WARNING: opencv-python not installed. Run: pip install opencv-python", flush=True)
        args.record = False

obs, info = env.reset()
step = 0
while app.is_running() and step < args.steps:
    # Random actions for env 0-1
    random_actions = torch.randn(2, 3, device="cuda:0")

    if trained_policy is not None:
        # Trained actions for env 2-3
        with torch.no_grad():
            obs_tensor = obs["policy"][2:4] if isinstance(obs, dict) else obs[2:4]
            if not isinstance(obs_tensor, torch.Tensor):
                obs_tensor = torch.as_tensor(obs_tensor, dtype=torch.float32)
            obs_tensor = obs_tensor.to("cuda:0")
            trained_actions, _ = trained_policy.compute({"observations": obs_tensor}, "policy")
            trained_actions = trained_actions * 3.0  # amplify for visibility
    else:
        trained_actions = torch.randn(2, 3, device="cuda:0")

    actions = torch.cat([random_actions, trained_actions], dim=0)
    obs, reward, terminated, truncated, info = env.step(actions)

    # Capture frame
    if args.record and video_writer is not None:
        try:
            import omni.kit.viewport.utility as vp_util
            viewport = vp_util.get_active_viewport()
            import asyncio
            frame = asyncio.get_event_loop().run_until_complete(
                viewport.schedule_capture({"format": "raw"}).wait_for_result()
            )
            if frame is not None:
                import numpy as np
                frame_np = np.frombuffer(frame, dtype=np.uint8).reshape(810, 1440, 4)[:, :, :3]
                frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
                video_writer.write(frame_bgr)
        except Exception:
            pass

    step += 1
    if step % 300 == 0:
        r = reward.cpu()
        print(f"Step {step}: random_reward={r[:2].mean():.2f}  trained_reward={r[2:].mean():.2f}", flush=True)

if video_writer is not None:
    video_writer.release()
    print(f"\nVideo saved: {args.output}", flush=True)

env.close()
app.close()
