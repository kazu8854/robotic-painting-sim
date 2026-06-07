# AWS で動かすクイックスタート

他の人がこのリポジトリをクローンして、AWS 上で学習を回すための手順。
所要時間: セットアップ約30分 + 学習2〜3時間。

---

## 前提

- AWS アカウントあり
- G系インスタンスのクォータ取得済み（初回は申請が必要）
- SSH 接続できる環境

---

## Step 1: インスタンス起動

### 推奨構成

| 項目 | 値 |
|------|-----|
| インスタンスタイプ | g5.xlarge（A10G 24GB）推奨 |
| AMI | Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04) |
| ストレージ | 100GB gp3 |
| セキュリティグループ | SSH (22) のみ |

```bash
# AWS CLI で起動する例
aws ec2 run-instances \
  --image-id ami-xxxxxxxxx \
  --instance-type g5.xlarge \
  --key-name your-key \
  --security-group-ids sg-xxxxxxxx \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=robotic-painting-sim}]'
```

スポットインスタンスの場合（コスト7割削減）:
```bash
aws ec2 run-instances \
  --image-id ami-xxxxxxxxx \
  --instance-type g5.xlarge \
  --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}' \
  --key-name your-key \
  --security-group-ids sg-xxxxxxxx \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]'
```

---

## Step 2: SSH 接続 & GPU 確認

```bash
ssh -i your-key.pem ubuntu@<instance-ip>

# GPU 確認
nvidia-smi
# → A10G 24GB が見えれば OK
```

---

## Step 3: 環境セットアップ

```bash
# Miniforge インストール
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
eval "$(~/miniforge3/bin/conda shell.bash hook)"
echo 'eval "$(~/miniforge3/bin/conda shell.bash hook)"' >> ~/.bashrc

# conda 環境作成
conda create -n isaaclab python=3.11 -y
conda activate isaaclab

# Isaac Lab + Isaac Sim インストール
pip install "isaaclab[isaacsim,all]==2.3.2.post1" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install skrl

# setuptools 修正（pkg_resources 問題回避）
pip install "setuptools<71"

# Isaac Lab ソース（拡張モジュール）
git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
pip install --no-build-isolation -e IsaacLab/source/isaaclab
pip install --no-build-isolation -e IsaacLab/source/isaaclab_assets
pip install --no-build-isolation -e IsaacLab/source/isaaclab_tasks
pip install --no-build-isolation -e IsaacLab/source/isaaclab_rl
pip install --no-build-isolation -e IsaacLab/source/isaaclab_contrib

# h5py 修正
pip uninstall h5py -y && pip install --no-cache-dir h5py==3.10.0

# EULA 自動承諾
echo 'export OMNI_KIT_ACCEPT_EULA=yes' >> ~/.bashrc
export OMNI_KIT_ACCEPT_EULA=yes
```

---

## Step 4: プロジェクトクローン & 実行

```bash
# リポジトリクローン
git clone https://github.com/<your-username>/robotic-painting-sim.git
cd robotic-painting-sim

# 学習実行（headless）
# g5.xlarge なら num_envs=256 が余裕で動く
python train_simple.py --headless --num_envs=256 --max_iterations=300

# → 約1〜2時間で完了
# → checkpoints/paint_roller_trained.pt が生成される
```

---

## Step 5: 結果の取得

```bash
# S3 にアップロード
aws s3 cp checkpoints/paint_roller_trained.pt s3://your-bucket/models/

# または SCP でローカルに持ってくる
# (ローカルPC側で実行)
scp -i your-key.pem ubuntu@<instance-ip>:~/robotic-painting-sim/checkpoints/paint_roller_trained.pt .
```

---

## Step 6: インスタンス停止

```bash
# 忘れると課金され続けるので必ず停止
aws ec2 stop-instances --instance-ids i-xxxxxxxxx

# スポットなら terminate
aws ec2 terminate-instances --instance-ids i-xxxxxxxxx
```

---

## 全自動スクリプト（SSH 後にコピペで完了）

```bash
#!/bin/bash
set -e

# --- Setup ---
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
eval "$(~/miniforge3/bin/conda shell.bash hook)"

conda create -n isaaclab python=3.11 -y
conda activate isaaclab

pip install "isaaclab[isaacsim,all]==2.3.2.post1" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install skrl "setuptools<71"

git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
pip install --no-build-isolation -e IsaacLab/source/isaaclab
pip install --no-build-isolation -e IsaacLab/source/isaaclab_assets
pip install --no-build-isolation -e IsaacLab/source/isaaclab_tasks
pip install --no-build-isolation -e IsaacLab/source/isaaclab_rl
pip install --no-build-isolation -e IsaacLab/source/isaaclab_contrib
pip uninstall h5py -y && pip install --no-cache-dir h5py==3.10.0

export OMNI_KIT_ACCEPT_EULA=yes

# --- Clone & Train ---
git clone https://github.com/<your-username>/robotic-painting-sim.git
cd robotic-painting-sim
python train_simple.py --headless --num_envs=256 --max_iterations=300

echo "Done! Model saved at: checkpoints/paint_roller_trained.pt"
```

---

## トラブルシューティング

| 症状 | 原因 | 対策 |
|------|------|------|
| `nvidia-smi` でGPUが見えない | AMI にドライバがない | Deep Learning AMI を使う |
| VRAM 不足 | num_envs が多すぎ | `--num_envs=128` に下げる |
| `No module named 'isaaclab.sim'` | 拡張未インストール | Step 3 の pip install -e を再実行 |
| SSH 切断で学習が止まる | ターミナル切断 | `tmux` or `nohup` で実行 |
| スポットが中断された | スポットの仕組み | チェックポイント保存を有効にして再開 |

### SSH 切断対策（重要）

```bash
# tmux で実行すれば SSH 切れても学習続行
tmux new -s train
conda activate isaaclab
cd robotic-painting-sim
python train_simple.py --headless --num_envs=256 --max_iterations=300

# デタッチ: Ctrl+B → D
# 再接続: tmux attach -t train
```

---

## コスト目安

| 構成 | 1回の学習 | 所要時間 |
|------|----------|---------|
| g5.xlarge オンデマンド | ~$2.4 (~¥360) | 2時間 |
| g5.xlarge スポット | ~$0.7 (~¥110) | 2時間 |
| g4dn.xlarge スポット | ~$0.4 (~¥65) | 4時間 |

※ 学習終了後すぐインスタンスを停止/終了すること。
