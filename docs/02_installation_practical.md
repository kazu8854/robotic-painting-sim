# Isaac Sim + Isaac Lab インストールガイド（実践版）

本プロジェクトで実際に動作確認した手順をまとめています。

---

## 環境別クイックリファレンス

| 環境 | GPU | 特徴 |
|------|-----|------|
| Windows ネイティブ | RTX 4060 (8GB) | GUI可、学習可（headless推奨） |
| AWS G系インスタンス | T4/A10G/A100 | headless専用、大規模学習向き |

---

## 方法1: Windows ネイティブ（RTX 4060）

### 前提
- Windows 11
- NVIDIA ドライバ 591.86（580.88推奨だが動作確認済み）
- RTX 4060 8GB VRAM
- Dドライブに30GB以上の空き

### 手順

#### 1. Miniforge インストール（ライセンスフリー）

```powershell
# ダウンロード
Invoke-WebRequest -Uri "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe" -OutFile "$env:TEMP\Miniforge3.exe"

# Dドライブにサイレントインストール
Start-Process -Wait -FilePath "$env:TEMP\Miniforge3.exe" -ArgumentList "/S","/InstallationType=JustMe","/RegisterPython=0","/AddToPath=0","/D=D:\miniforge3"
```

#### 2. conda 環境作成

```powershell
D:\miniforge3\Scripts\conda.exe create -n isaaclab python=3.11 -y
```

#### 3. Isaac Lab + Isaac Sim インストール

```powershell
D:\miniforge3\envs\isaaclab\python.exe -m pip install "isaaclab[isaacsim,all]==2.3.2.post1" --extra-index-url https://pypi.nvidia.com
D:\miniforge3\envs\isaaclab\python.exe -m pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
D:\miniforge3\envs\isaaclab\python.exe -m pip install skrl
```

#### 4. Isaac Lab 拡張モジュール（ソースから）

```powershell
cd D:\
git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git

# setuptools を pkg_resources 対応版に
D:\miniforge3\envs\isaaclab\python.exe -m pip install "setuptools<71"

# 拡張インストール
D:\miniforge3\envs\isaaclab\python.exe -m pip install --no-build-isolation -e D:\IsaacLab\source\isaaclab
D:\miniforge3\envs\isaaclab\python.exe -m pip install --no-build-isolation -e D:\IsaacLab\source\isaaclab_assets
D:\miniforge3\envs\isaaclab\python.exe -m pip install --no-build-isolation -e D:\IsaacLab\source\isaaclab_tasks
D:\miniforge3\envs\isaaclab\python.exe -m pip install --no-build-isolation -e D:\IsaacLab\source\isaaclab_rl
D:\miniforge3\envs\isaaclab\python.exe -m pip install --no-build-isolation -e D:\IsaacLab\source\isaaclab_contrib
```

#### 5. h5py 修正（DLL問題回避）

```powershell
D:\miniforge3\envs\isaaclab\python.exe -m pip uninstall h5py -y
D:\miniforge3\envs\isaaclab\python.exe -m pip install --no-cache-dir h5py==3.10.0
```

#### 6. Vulkan シェーダー問題の修正

ドライバ 591.86 では Vulkan デュアルアダプター問題が発生する。
Kit ファイルで DirectX モードに切り替え:

```powershell
# ファイルの場所
# D:\miniforge3\envs\isaaclab\Lib\site-packages\isaacsim\apps\isaacsim.exp.base.python.kit

# 以下の行を変更:
# vulkan = true → vulkan = false
```

#### 7. 実行

```powershell
# EULA承諾（初回のみ必要、環境変数で自動化）
$env:OMNI_KIT_ACCEPT_EULA="yes"

# headless 学習
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\train_simple.py --headless --max_iterations=300

# GUI 付き確認
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\run_gui3.py
```

### 注意事項
- `--num_envs=64` が RTX 4060 8GB での上限目安（headless）
- GUI 付きは `--num_envs=4〜16`
- 初回起動時はアセットダウンロード（Franka USD等）で数分待つ
- シェーダーキャッシュ構築も初回のみ時間がかかる

---

## 方法2: AWS G系インスタンス（headless 学習）

### 推奨インスタンス

| インスタンス | GPU | VRAM | 用途 |
|-------------|-----|------|------|
| g4dn.xlarge | T4 | 16GB | 小規模テスト（64〜256 envs） |
| g5.xlarge | A10G | 24GB | 中規模学習（256〜1024 envs） |
| g5.2xlarge | A10G | 24GB | CPU余裕あり |
| p4d.24xlarge | A100 ×8 | 320GB | 大規模（数千 envs、マルチGPU） |

### AMI
- **Ubuntu 22.04** + NVIDIA ドライバ付き AMI
- Deep Learning AMI (Ubuntu 22.04) を推奨

### 手順

```bash
# 1. GPU確認
nvidia-smi

# 2. Miniforge インストール
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
eval "$(~/miniforge3/bin/conda shell.bash hook)"

# 3. 環境作成
conda create -n isaaclab python=3.11 -y
conda activate isaaclab

# 4. Isaac Lab + Isaac Sim
pip install "isaaclab[isaacsim,all]==2.3.2.post1" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install skrl

# 5. Isaac Lab 拡張
pip install "setuptools<71"
git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
pip install --no-build-isolation -e IsaacLab/source/isaaclab
pip install --no-build-isolation -e IsaacLab/source/isaaclab_assets
pip install --no-build-isolation -e IsaacLab/source/isaaclab_tasks
pip install --no-build-isolation -e IsaacLab/source/isaaclab_rl
pip install --no-build-isolation -e IsaacLab/source/isaaclab_contrib

# 6. h5py 修正
pip uninstall h5py -y && pip install --no-cache-dir h5py==3.10.0

# 7. EULA承諾
export OMNI_KIT_ACCEPT_EULA=yes

# 8. 実行（headless必須）
python train_simple.py --headless --num_envs=256 --max_iterations=1000
```

### AWS 固有の注意点

- **GUI 不可**: G系インスタンスは headless 専用。GUIが必要なら DCV や VNC を設定
- **ドライバ**: Deep Learning AMI なら事前インストール済み。580.x 系推奨
- **ストレージ**: EBS を 100GB 以上確保（Isaac Sim のキャッシュが大きい）
- **セキュリティグループ**: 特にポート開放不要（学習はローカル完結）
- **スポットインスタンス**: 長時間学習はスポットで安く（チェックポイント保存必須）
- **S3 連携**: 学習済みモデルは S3 にアップロードして Windows で確認

### コスト目安（東京リージョン）

| インスタンス | オンデマンド/h | スポット/h | 備考 |
|-------------|--------------|-----------|------|
| g4dn.xlarge | ~$0.71 | ~$0.21 | テスト用 |
| g5.xlarge | ~$1.19 | ~$0.36 | 本番学習 |

---

## トラブルシューティング

| 問題 | 原因 | 対策 |
|------|------|------|
| `ModuleNotFoundError: No module named 'isaaclab.sim'` | Isaac Lab 拡張未インストール | ソースから `-e` インストール |
| `DLL load failed (h5py)` | h5py バージョン不整合 | `h5py==3.10.0` に固定 |
| `Cannot load shader file` | Vulkan デュアルアダプター問題 | kit ファイルで `vulkan = false` |
| `No device could be created` (WSL2) | WSL2 に Vulkan ドライバなし | Windows ネイティブで実行 |
| `FileNotFoundError: USD file not found at path at: 'None/...'` | asset_root 未設定 | `carb.settings` で cloud URL を設定 |
| `pkg_resources` エラー | setuptools 82+ で削除された | `setuptools<71` にダウングレード |
| VRAM 不足クラッシュ | num_envs が多すぎ | `--num_envs` を半分に |

---

## プロジェクト実行コマンド早見表

```powershell
# Windows: 環境変数設定（毎セッション）
$env:OMNI_KIT_ACCEPT_EULA="yes"

# 学習（headless、推奨）
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\train_simple.py --headless --max_iterations=300

# GUI デモ（カメラ引き）
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\run_gui3.py

# 比較デモ（学習前 vs 学習後）
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\compare_demo.py
```

---

## バージョン情報（動作確認済み）

| パッケージ | バージョン |
|-----------|----------|
| Isaac Sim | 5.1.0 |
| Isaac Lab | 0.54.2 (v2.3.2) |
| Python | 3.11.15 |
| PyTorch | 2.7.0+cu128 |
| skrl | 2.1.0 |
| Miniforge (conda) | 26.3.2 |
| OS | Windows 11 |
| GPU | RTX 4060 8GB |
| ドライバ | 591.86 |
