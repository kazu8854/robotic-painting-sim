# デモ実行 & 録画ガイド

## 比較デモの実行

学習前（ランダム）と学習後（学習済みポリシー）のロボットを並べて表示するデモ。

### 基本実行（GUI表示）

```powershell
$env:OMNI_KIT_ACCEPT_EULA="yes"
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\run\compare_demo.py
```

### 動画録画付き

```powershell
# opencv が必要（初回のみ）
D:\miniforge3\envs\isaaclab\python.exe -m pip install opencv-python

# 録画（GUI付き + mp4保存）
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\run\compare_demo.py --record --output D:\isaaclab-project\compare_demo.mp4

# headless 録画（GUI なし、mp4 だけ生成）
D:\miniforge3\envs\isaaclab\python.exe D:\isaaclab-project\run\compare_demo.py --record --headless --output D:\isaaclab-project\compare_demo.mp4
```

### オプション一覧

| フラグ | デフォルト | 説明 |
|--------|----------|------|
| `--record` | off | mp4 動画を保存 |
| `--headless` | off | GUI なしで実行 |
| `--output` | `compare_demo.mp4` | 出力ファイルパス |
| `--fps` | 30 | 動画のフレームレート |
| `--steps` | 3000 | シミュレーションステップ数 |

---

## 現在のシーン配置

```
              壁 (x=0.91, 0.6x0.6m)
               │
               │  ← 0.16m gap
               │
    [ローラーヘッド]──[柄 50cm]──[Franka hand]──[Franka arm]──[Base]
         (青)          (灰, X軸方向)              (x=0)
```

### 配置パラメータ

| 項目 | 値 | ファイル |
|------|-----|---------|
| 壁の位置 | x=0.91, y=0, z=0.7 | `paint_roller_simple_cfg.py` |
| 壁のサイズ | 0.08 x 0.6 x 0.6 m | 同上 |
| 柄の長さ | 50cm (axis=X) | 同上 |
| 柄の半径 | 1.2cm | 同上 |
| ローラーヘッド | r=4cm, h=20cm (axis=Y) | `paint_roller_simple_env.py` |
| ローラーヘッド位置 | 柄の先端 (x=+0.29) | 同上 |
| Joint 接続 | 柄の後端(-0.25,0,0) → hand(0,0,0.05) | 同上 |
| 環境間隔 | 3.0m | cfg |

### カメラ設定

```python
set_camera_view(eye=[2.0, 4.0, 2.5], target=[2.0, 1.5, 0.7])
```

- 側面斜め上から
- ローラーの動きが見える角度
- 4台すべてが画角内

---

## 学習済みモデルの使い方

### チェックポイントの場所

学習完了後に自動保存:
```
D:\isaaclab-project\checkpoints\paint_roller_trained.pt
```

※ PowerShell の作業ディレクトリによっては `C:\Users\<user>\checkpoints\` に保存される場合あり。

### モデルの中身

skrl 形式で保存:
```python
{
    "policy": {...},    # Policy ネットワークの state_dict
    "value": {...},     # Value ネットワークの state_dict  
    "optimizer": {...}  # Optimizer の state
}
```

### 手動でモデルをロード

```python
import torch
checkpoint = torch.load("checkpoints/paint_roller_trained.pt", map_location="cuda:0")
policy_state = checkpoint["policy"]  # Policy の重み
```

---

## デモで見えるもの

| 環境 | ポリシー | 期待される動き |
|------|---------|--------------|
| Env 0-1 (左) | ランダム | めちゃくちゃに暴れる |
| Env 2-3 (右) | 学習済み | 壁の方向に腕を伸ばす動き |

### 学習済みポリシーの動きが小さい場合

`compare_demo.py` でアクションを増幅しています:
```python
trained_actions = trained_actions * 3.0  # amplify for visibility
```

この値を大きくすると動きが派手に、小さくすると控えめになります。

---

## トラブルシューティング

| 症状 | 対策 |
|------|------|
| ローラーが動かない | 壁にめり込んでいる → 壁を離す |
| 4台見えない | カメラの `eye` を調整 |
| モデルが見つからない | `checkpoints/paint_roller_trained.pt` のパス確認 |
| `--record` で真っ黒な動画 | headless だとビューポート画像が取れない場合あり → GUI付きで録画 |
| 動画が保存されない | `opencv-python` がインストールされているか確認 |

---

## Windows ゲームバーでの録画（代替手段）

スクリプトの `--record` が動かない場合:

1. `Win + G` でゲームバーを開く
2. 録画ボタン（●）を押す
3. デモを実行
4. 録画停止 → `C:\Users\<user>\Videos\Captures\` に保存
