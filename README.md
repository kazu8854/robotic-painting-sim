# 🎨 robotic-painting-sim

ロボットアームがローラーで壁を「上手に」塗ることを学習する RL 環境。  
**上手く塗らないとペンキが垂れる** という物理制約をシミュレーションし、最適な塗装動作を自動発見する。

Built on NVIDIA Isaac Sim + Isaac Lab.

---

## デモ動画

https://github.com/kazu8854/robotic-painting-sim/blob/main/media/demo.mp4

左: ランダム（学習前） / 右: 学習済みポリシー

---

## 構成

```
robotic-painting-sim/
├── tasks/paint_roller/              ← RL環境（コア）
│   ├── paint_roller_simple_cfg.py   ← 簡易版設定（位置制御）★推奨
│   ├── paint_roller_simple_env.py   ← 簡易版環境
│   ├── paint_roller_cfg.py          ← フル版設定（トルク制御）
│   └── paint_roller_env.py          ← フル版環境
│
├── train.py                  ← 学習スクリプト（PPO, skrl）
├── compare_demo.py                  ← 比較デモ（ランダム vs 学習済み）
│
├── assets/
│   └── paint_roller_tool.usd        ← ローラーツール（共有用）
│
├── scripts/
│   ├── create_roller_usd.py         ← USD 生成
│   └── setup_windows.ps1            ← Windows セットアップ
│
└── docs/
    ├── 01_installation_guide.md     ← 初期ガイド
    ├── 02_installation_practical.md ← 実践版セットアップ（Windows/AWS）
    ├── 03_roadmap.md                ← ロードマップ & 現状比較
    ├── 04_project_structure.md      ← プロジェクト構成説明
    ├── 05_learning_resources.md     ← 学習リソースガイド
    ├── 06_training_cost_estimates.md← 学習コスト概算
    └── 07_cosmos_imitation_pipeline.md ← Cosmos パイプライン構想
```

---

## クイックスタート（Windows）

```powershell
# 環境変数
$env:OMNI_KIT_ACCEPT_EULA="yes"

# 学習（headless, RTX 4060 で 2-3 時間）
D:\miniforge3\envs\isaaclab\python.exe run/train.py --headless --max_iterations=300

# 比較デモ（学習前 vs 学習後）
D:\miniforge3\envs\isaaclab\python.exe run/compare_demo.py

# 比較デモ + 動画録画
D:\miniforge3\envs\isaaclab\python.exe run/compare_demo.py --record

# headless で動画だけ生成
D:\miniforge3\envs\isaaclab\python.exe run/compare_demo.py --record --headless --output result.mp4
```

録画には `opencv-python` が必要:
```powershell
D:\miniforge3\envs\isaaclab\python.exe -m pip install opencv-python
```

セットアップ手順は [docs/02_installation_practical.md](docs/02_installation_practical.md) を参照。

---

## 技術スタック

| パッケージ | バージョン |
|-----------|----------|
| Isaac Sim | 5.1.0 |
| Isaac Lab | 0.54.2 (v2.3.2) |
| Python | 3.11 |
| PyTorch | 2.7.0+cu128 |
| skrl | 2.1.0 |

---

## タスク設計

### 報酬構造

| 項目 | スケール | 意味 |
|------|---------|------|
| 壁への距離 | +1.0 | 壁に近づく（shaping） |
| カバレッジ | +10.0 | 新しいセルを塗った |
| 垂れペナルティ | -3.0 | 強く押しすぎ＋遅すぎ |
| アクション率 | -0.005 | 滑らかな動き |
| 完了ボーナス | +100.0 | 90%以上カバー |

### 垂れる条件

```
接触力 > 10N  AND  EE速度 < 0.03 m/s → 垂れ（ペナルティ）
```

---

## ロードマップ

- [x] Isaac Sim + Isaac Lab 環境構築
- [x] RL 環境実装（簡易版: 位置制御）
- [x] PPO 学習パイプライン
- [ ] OSC（Operational Space Control）への切替
- [ ] テレオペ + 模倣学習
- [ ] Cosmos パイプラインによるデータ拡張
- [ ] ドメインランダマイゼーション
- [ ] Sim2Real

---

## ドキュメント

| Doc | 内容 |
|-----|------|
| [インストール](docs/02_installation_practical.md) | Windows / AWS セットアップ手順 |
| [AWS クイックスタート](docs/08_aws_quickstart.md) | 他の人がAWSで即動かす手順 |
| [ロードマップ](docs/03_roadmap.md) | 本番までのステップと現状比較 |
| [学習コスト](docs/06_training_cost_estimates.md) | ユースケース別の学習時間・コスト概算 |
| [Cosmos パイプライン](docs/07_cosmos_imitation_pipeline.md) | 模倣学習の効率化構想 |
| [学習リソース](docs/05_learning_resources.md) | 参考書籍・論文・講義リスト |
| [FAQ](docs/09_faq_troubleshooting.md) | よくある問題と解決策 |

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Disclaimer

- 本プロジェクトは研究・学習目的のプロトタイプです。実機への適用には十分な安全検証が必要です。
- NVIDIA Isaac Sim / Isaac Lab の利用には [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) への同意が必要です。
- 学習済みモデルの性能は環境設定・ハイパーパラメータに依存し、実環境での動作を保証するものではありません。
- 塗装作業に関する物理パラメータ（粘度、摩擦等）は簡易的な近似値であり、実際の材料特性とは異なる場合があります。
