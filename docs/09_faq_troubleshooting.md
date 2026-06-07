# よくある問題と解決策 (FAQ / Troubleshooting)

実際にセットアップ・開発中にハマったポイントと解決策をまとめています。

---

## 環境構築

### ❌ WSL2 で Isaac Sim が動かない

**症状:**
```
[Error] [gpu.foundation.plugin] No device could be created.
It appears that there are no "nvidia" device nodes.
```

**原因:** WSL2 は `/dev/nvidia*` デバイスノードが存在せず、Isaac Sim が必要とする Vulkan GPU Foundation を初期化できない。`nvidia-smi` は動く（CUDA計算は可能）が、Vulkan レンダリングは不可。

**解決策:** **Windows ネイティブで実行する。** WSL2 は Isaac Sim のシミュレーション実行には使えない。コード編集・Git管理は WSL2 で行い、実行は Windows 側で。

---

### ❌ Windows で「Cannot load shader file 'GenerateMipMap.comp.hlsl'」

**症状:**
```
[Error] [gpu.foundation.plugin] Cannot load shader file 'rtx/system/GenerateMipMap.comp.hlsl'
[Error] [gpu.foundation.plugin] Failed to compile compute shader
```

**原因:** ドライバ 591.86 での Vulkan デュアルアダプター問題。Windows が NVIDIA GPU と「Microsoft Direct3D12 (NVIDIA)」の2つのデバイスを認識し、Vulkan のフラグが衝突する。

**解決策:** Kit ファイルで Vulkan を無効化し DirectX モードに切り替える:
```
# ファイル: D:\miniforge3\envs\isaaclab\Lib\site-packages\isaacsim\apps\isaacsim.exp.base.python.kit
# 変更: vulkan = true → vulkan = false
```

**注意:** headless モードではこのエラーが出ても学習自体は動作する。GUI が必要な場合のみこの修正が必要。

---

### ❌ `ModuleNotFoundError: No module named 'isaaclab.sim'`

**症状:** Isaac Lab をインストールしたのに `isaaclab.sim` が見つからない。

**原因:** `pip install isaaclab` で入るのは CLI メタパッケージのみ。実際のサブモジュール（`isaaclab.sim`, `isaaclab.envs` 等）は Isaac Lab をソースからインストールする必要がある。

**解決策:**
```bash
git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
pip install --no-build-isolation -e IsaacLab/source/isaaclab
pip install --no-build-isolation -e IsaacLab/source/isaaclab_assets
pip install --no-build-isolation -e IsaacLab/source/isaaclab_tasks
pip install --no-build-isolation -e IsaacLab/source/isaaclab_rl
pip install --no-build-isolation -e IsaacLab/source/isaaclab_contrib
```

---

### ❌ `ModuleNotFoundError: No module named 'pkg_resources'`

**症状:** Isaac Lab の `-e` インストール時にビルドが失敗する。

**原因:** setuptools 72+ で `pkg_resources` が削除された。`flatdict` 等の古いパッケージがビルド時にこれを要求する。

**解決策:**
```bash
pip install "setuptools<71"
pip install --no-build-isolation -e IsaacLab/source/isaaclab
```

---

### ❌ `DLL load failed while importing _errors` (h5py)

**症状:** Windows で環境作成時に h5py の DLL エラー。

**原因:** pip でインストールされる h5py のバージョンと、Isaac Sim が持つ HDF5 ライブラリのバージョン不整合。

**解決策:**
```bash
pip uninstall h5py -y
pip install --no-cache-dir h5py==3.10.0
```

---

### ❌ `FileNotFoundError: USD file not found at path at: 'None/Isaac/IsaacLab/...'`

**症状:** Franka のモデルファイルが見つからない。パスが `None/...` から始まる。

**原因:** Isaac Sim の `/persistent/isaac/asset_root/cloud` 設定が未初期化。

**解決策:** スクリプト内で SimulationApp 起動後に設定:
```python
import carb
carb.settings.get_settings().set(
    "/persistent/isaac/asset_root/cloud",
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
)
```

---

### ❌ EULA が対話的に聞かれてスクリプトが止まる

**症状:** 初回起動時に「Do you accept the EULA? (Yes/No)」で入力待ちになる。

**解決策:** 環境変数で事前に承諾:
```bash
# Linux
export OMNI_KIT_ACCEPT_EULA=yes

# Windows (PowerShell)
$env:OMNI_KIT_ACCEPT_EULA="yes"

# Python スクリプト内
import os
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
```

---

## 学習実行

### ❌ skrl 2.1.0 で `PPO_DEFAULT_CONFIG` が見つからない

**症状:**
```
ImportError: cannot import name 'PPO_DEFAULT_CONFIG' from 'skrl.agents.torch.ppo'
```

**原因:** skrl 2.1.0 で API が変更された。

**解決策:** dict で直接設定を渡す:
```python
from skrl.agents.torch.ppo import PPO

cfg_ppo = {
    "rollouts": 32,
    "learning_epochs": 4,
    "mini_batches": 4,
    "discount_factor": 0.99,
    "gae_lambda": 0.95,       # ← "lambda" ではなく "gae_lambda"
    "learning_rate": 1e-3,
    "grad_norm_clip": 1.0,
    "entropy_loss_scale": 0.005,
}

agent = PPO(models=models, memory=memory, cfg=cfg_ppo, ...)
```

---

### ❌ skrl 2.1.0 で `Model.__init__()` のエラー

**症状:**
```
TypeError: Model.__init__() takes 1 positional argument but 4 were given
```

**原因:** skrl 2.1.0 では Model の init が全てキーワード引数に変更。

**解決策:**
```python
# ❌ 旧API
Model.__init__(self, observation_space, action_space, device)

# ✅ 新API (skrl 2.1.0)
Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
```

---

### ❌ skrl 2.1.0 で `inputs["states"]` が None

**症状:**
```
TypeError: linear(): argument 'input' (position 1) must be Tensor, not NoneType
```

**原因:** skrl 2.1.0 では観測のキーが `"states"` → `"observations"` に変更。

**解決策:**
```python
# ❌ 旧API
def compute(self, inputs, role):
    return self.net(inputs["states"]), self.log_std_parameter, {}

# ✅ 新API (skrl 2.1.0)
def compute(self, inputs, role):
    return self.net(inputs["observations"]), {"log_std": self.log_std_parameter}
```

---

### ❌ skrl 2.1.0 で `ValueError: too many values to unpack`

**症状:** `compute` の戻り値が3個だとエラー。

**原因:** skrl 2.1.0 では `compute` は 2 値（output, dict）を返す。

**解決策:**
```python
# ❌ 旧API (3値)
return self.net(inputs["observations"]), self.log_std_parameter, {}

# ✅ 新API (2値)
return self.net(inputs["observations"]), {"log_std": self.log_std_parameter}
```

---

## シミュレーション

### ❌ ローラーが壁を貫通する

**原因:** 壁が薄すぎる / ソルバー反復回数不足 / CCD 無効。

**解決策:**
```python
# 壁を厚く（2cm → 10cm）
size=(0.10, 0.8, 0.8)

# PhysX 設定強化
sim: SimulationCfg = SimulationCfg(
    physx=sim_utils.PhysxCfg(
        solver_type=1,
        min_position_iteration_count=8,
        min_velocity_iteration_count=2,
        enable_ccd=True,
    ),
)
```

---

### ❌ ContactSensor で「no rigid bodies found」エラー

**症状:**
```
RuntimeError: Sensor at path '...' could not find any bodies with contact reporter API.
```

**原因:** 接触センサーを付けるオブジェクトのスポーン設定に `activate_contact_sensors=True` がない。

**解決策:**
```python
spawn=sim_utils.CylinderCfg(
    ...
    activate_contact_sensors=True,  # ← これを追加
)
```

---

### ❌ 初回起動がものすごく遅い（数分〜10分）

**原因:** 初回は以下が発生する（2回目以降はキャッシュされる）:
1. NVIDIA Omniverse 拡張のダウンロード
2. シェーダーキャッシュの構築
3. Franka 等のロボットモデル（USD）のダウンロード

**対策:** 初回は待つしかない。2回目以降は数十秒で起動する。

---

## Tips

### SSH 切断で学習が止まる（AWS）

```bash
# tmux を使う
tmux new -s train
python train_simple.py --headless --num_envs=256 --max_iterations=300
# Ctrl+B → D でデタッチ
# tmux attach -t train で再接続
```

### Windows でスリープさせない

学習中に PC がスリープすると GPU 計算が止まる:
```powershell
powercfg /change standby-timeout-ac 0
```

### `[Error]` ログの大半は問題ない

Isaac Sim は stderr に出力されたものを全て `[Error]` タグで表示する。`[skrl:INFO]` 等の中身が INFO/WARNING なら正常動作。実際のエラーは `Traceback` が続くもの。
