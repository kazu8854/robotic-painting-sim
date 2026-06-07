# Isaac Sim + Isaac Lab インストールガイド
# Windows 11 + WSL2 + RTX 4060 (VRAM 8GB)

## 概要

RTX 4060 (8GB VRAM) は公式最低要件(16GB)を下回りますが、
**実際には動作します**。制約付きですがシーン作成やRL学習が可能です。

### 制約事項
- 大規模シーン（16MP超のレンダリング）は困難
- 学習時は `--num_envs` を低めに設定（20〜1000程度）
- 複雑なシーンでは headless モード推奨
- VRAM 不足でクラッシュする場合あり → 環境数を減らす

---

## Step 1: Windows 11 の確認

```powershell
# バージョン確認（Build 22000以降が必要）
winver
```

- Windows 10 は**サポート外**
- Windows 11 が必須

---

## Step 2: NVIDIA ドライバのインストール

**重要: Isaac Sim が推奨するドライババージョンを使うこと。**

1. https://www.nvidia.com/en-us/drivers/ からドライバをダウンロード
2. バージョン: **580.x 系**（581.42推奨。最新版は逆に不安定な場合あり）
3. インストール時「Custom (Advanced)」→「Perform a clean installation」を選択
4. 再起動

```powershell
# 確認
nvidia-smi
```

> ⚠️ ドライバが新しすぎるとクラッシュする事例あり（591.86等）。
> Isaac Sim ドキュメントの推奨バージョンに合わせること。

---

## Step 3: Isaac Sim のインストール（バイナリ版）

最も確実な方法。まず Isaac Sim 単体が動くことを確認する。

1. https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html にアクセス
2. Windows 版バイナリをダウンロード
3. `C:\isaac-sim` に展開
4. `isaac-sim.bat` を実行

```powershell
cd C:\isaac-sim
.\isaac-sim.bat
```

初回起動時:
- EULA 同意が必要
- シェーダーキャッシュ構築に **最大15分** かかる
- 右下のプログレスバーを確認

---

## Step 4: Miniconda のインストール

Isaac Lab で Python 環境を管理するために Miniconda を使用。

1. https://docs.conda.io/en/latest/miniconda.html から
   `Miniconda3-py311` (Python 3.11) をダウンロード
2. インストール

```powershell
# 確認
conda --version
python --version  # 3.11.x であること
```

> 既存の Python がある場合は競合注意。Conda 環境内で作業する。

---

## Step 5: Isaac Lab のインストール (pip)

```powershell
# Conda 環境作成
conda create -n isaaclab python=3.11 -y
conda activate isaaclab

# Isaac Sim (pip版) インストール
pip install isaacsim[all]

# 動作確認
python -c "from isaacsim import SimulationApp; print('Isaac Sim OK')"

# Isaac Lab リポジトリをクローン
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab

# Isaac Lab インストール
isaaclab.bat --install
```

### よくあるエラーと対処

| エラー | 対処 |
|--------|------|
| `ModuleNotFoundError: No module named 'skrl'` | `pip install skrl` |
| `PackageNotFoundError: rsl-rl-lib` | `pip install rsl-rl-lib` |
| `ImportError: DLL load failed (_errors)` | `pip uninstall h5py -y && pip install --no-cache-dir h5py==3.10.0` |
| `GPU crash is detected (Vulkan)` | ドライバを推奨バージョンにロールバック |
| VRAM不足クラッシュ | `--num_envs` を減らす or `--headless` で実行 |

---

## Step 6: 動作確認（学習テスト）

```powershell
conda activate isaaclab
cd IsaacLab

# ヘッドレス（GUI無し）で学習テスト - 最も安全
python scripts/reinforcement_learning/skrl/train.py --task=Isaac-Ant-v0 --num_envs=20 --headless

# GUI付きで学習（VRAM余裕があれば）
python scripts/reinforcement_learning/skrl/train.py --task=Isaac-Ant-v0 --num_envs=20
```

成功すれば Ant（アリ型ロボット）が歩行を学習する様子が見える。

---

## Step 7: WSL2 での利用（オプション）

Windows ネイティブで動作確認できた後、WSL2でも利用可能。

```powershell
# WSL2 インストール
wsl --install -d Ubuntu-22.04
```

WSL2 内:
```bash
sudo apt update && sudo apt upgrade -y
nvidia-smi  # GPU が認識されることを確認

# Miniconda インストール
wget https://repo.anaconda.com/miniconda/Miniconda3-py311_25.1.1-1-Linux-x86_64.sh
bash Miniconda3-py311_25.1.1-1-Linux-x86_64.sh

# 以降 Step 5 と同じ手順
```

> WSL2 ではヘッドレスモードが基本。GUI表示には追加設定が必要。

---

## RTX 4060 での運用Tips

1. **`--num_envs` は小さく始める**: 20 → 100 → 1000 と段階的に増やす
2. **headless モードを活用**: 学習速度が上がり VRAM 節約
3. **シンプルなシーンから始める**: プリミティブ形状中心で
4. **ドライバは推奨版を固定**: 自動更新を無効にする
5. **キャッシュ管理**: `pip cache purge` / `conda clean --all` で容量確保

---

## ディレクトリ構成

```
issac-sim/
├── docs/
│   ├── 01_installation_guide.md  ← このファイル
│   ├── 02_first_scene.md         ← 次: シーン作成
│   ├── 03_creating_parts.md      ← パーツ作成
│   └── 04_python_scripting.md    ← スクリプトリファレンス
└── scripts/                       ← 作成したPythonスクリプト
```

---

## 参考リンク

- [Isaac Sim 公式ドキュメント](https://docs.isaacsim.omniverse.nvidia.com/latest/)
- [Isaac Lab GitHub](https://github.com/isaac-sim/IsaacLab)
- [Isaac Lab pip インストール](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)
- [RTX 4060 での成功例](https://tech-multiverse.com/robotics/yes-you-can-train-robots-in-isaac-lab-on-an-rtx-4060/)
