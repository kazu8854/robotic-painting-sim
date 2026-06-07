# Paint Roller RL プロジェクト構成

## ディレクトリ構成

```
issac-sim-test/
├── issac-sim/                     ← ソース管理（WSL側マスター、Git管理）
│   ├── README.md
│   ├── docs/
│   │   ├── 01_installation_guide.md      ← 初期ガイド（参考用）
│   │   ├── 02_installation_practical.md  ← 実践版セットアップ手順
│   │   └── 03_roadmap.md                 ← ロードマップ & 現状比較
│   │
│   ├── tasks/paint_roller/               ← RL環境（コア）
│   │   ├── __init__.py
│   │   ├── register.py                   ← Gym 環境登録
│   │   ├── paint_roller_cfg.py           ← 環境設定（トルク制御版）
│   │   ├── paint_roller_env.py           ← 環境本体（トルク制御版）
│   │   ├── paint_roller_simple_cfg.py    ← 環境設定（位置制御・簡易版）★実行用
│   │   └── paint_roller_simple_env.py    ← 環境本体（位置制御・簡易版）★実行用
│   │
│   ├── train.py                          ← 学習スクリプト（トルク制御版、旧）
│   ├── train_simple.py                   ← 学習スクリプト（簡易版）★実行用
│   ├── compare_demo.py                   ← 比較デモ（ランダム vs 学習済み）
│   │
│   ├── assets/
│   │   └── paint_roller_tool.usd         ← ローラーツール USD（共有用）
│   │
│   ├── scripts/
│   │   ├── create_roller_usd.py          ← USD 生成スクリプト
│   │   ├── setup_windows.ps1             ← Windows セットアップ用
│   │   ├── paint_roller_scene.py         ← シーン確認（単体テスト用）
│   │   ├── paint_roller_logging.py       ← CSV ロギング版（単体テスト用）
│   │   └── paint_roller_drip.py          ← 垂れシミュレーション（単体テスト用）
│   │
│   └── Communication.log                 ← 開発経緯ログ
│
└── (Windows側: D:\isaaclab-project\)     ← 実行環境（WSLからコピー）
```

---

## 役割分担

### WSL側 (`~/issac-sim-test/issac-sim/`)
- **ソースコードの管理・編集** （Kiro で操作）
- **Git 管理**
- **ドキュメント作成**
- 変更後に Windows 側へコピーして実行

### Windows側 (`D:\isaaclab-project\`)
- **Isaac Sim の実行**（GPU + Vulkan が必要）
- **学習の実行** (`train_simple.py --headless`)
- **GUI デモ** (`run_gui3.py`, `compare_demo.py`)
- **チェックポイント保存** (`checkpoints/`)

---

## WSL → Windows のコピーコマンド

```bash
# 全体コピー（初回 or 大幅変更時）
cp -r ~/issac-sim-test/issac-sim/{tasks,assets,train_simple.py,compare_demo.py,docs} /mnt/d/isaaclab-project/

# 個別コピー（環境ファイル変更時）
cp ~/issac-sim-test/issac-sim/tasks/paint_roller/*.py /mnt/d/isaaclab-project/tasks/paint_roller/
cp ~/issac-sim-test/issac-sim/train_simple.py /mnt/d/isaaclab-project/
```

---

## 不要ファイル（削除候補）

Windows 側にある一時テストファイル:
- `test_isaacsim.py` — 初期動作確認用（不要）
- `test_train.py` / `test_train2.py` — 開発中テスト（不要）
- `run_gui.py` / `run_gui2.py` — 旧版 GUI デモ（`run_gui3.py` に統合済み）

---

## 実行に必要なファイル（最小セット）

```
D:\isaaclab-project\
├── tasks/paint_roller/
│   ├── __init__.py
│   ├── register.py
│   ├── paint_roller_simple_cfg.py
│   └── paint_roller_simple_env.py
├── assets/
│   └── paint_roller_tool.usd        （簡易版では未使用だが共有用に残す）
├── train_simple.py
├── compare_demo.py
├── run_gui3.py
└── checkpoints/                      （学習後に自動生成）
    └── paint_roller_trained.pt
```

旧版（トルク制御）のファイルは WSL 側にソースとして残すが、Windows 実行時は不要。
