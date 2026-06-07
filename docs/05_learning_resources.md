# ロボット制御 & 強化学習 — 学習リソースガイド

このプロジェクトに関連する知識を体系的に学ぶための参考資料集。
レベル別・トピック別に整理。

---

## 全体像: 何を学ぶ必要があるか

```
[ロボット制御の基礎]
  ├── 運動学（キネマティクス）  ← アームの幾何学
  ├── 動力学（ダイナミクス）    ← 力とトルクの関係
  ├── 制御理論                  ← PD制御、OSC、MPC
  │
[強化学習]
  ├── 基礎（MDP、方策勾配）
  ├── PPO / SAC              ← 今使ってるアルゴリズム
  ├── 模倣学習                ← デモから学ぶ
  │
[シミュレーション]
  ├── Isaac Sim / Lab         ← 使ってるツール
  ├── USD / PhysX             ← 中の技術
  │
[Sim2Real]
  └── ドメインランダマイゼーション、実機転移
```

---

## 1. ロボット制御の基礎

### 入門（まずこれ）

| 資料 | 形式 | 内容 |
|------|------|------|
| [ロボティクス — 機構・力学・制御（コロナ社）](https://www.coronasha.co.jp/np/isbn/9784339045420/) | 教科書（日本語） | 日本の大学で最も使われるロボット工学教科書。運動学〜力制御 |
| [ロボット制御基礎論（コロナ社）吉川恒夫](https://www.coronasha.co.jp/np/isbn/9784339045246/) | 教科書（日本語） | マニピュレータの制御理論。OSC的な考え方の日本語解説 |
| [ロボット工学の基礎（第3版）川﨑晴久](https://www.morikita.co.jp/books/mid/091583) | 教科書（日本語） | 図が多く初心者向け。順/逆運動学、ヤコビアンを丁寧に解説 |
| [Modern Robotics (Lynch & Park)](http://hades.mech.northwestern.edu/index.php/Modern_Robotics) | 教科書+動画（英語） | 無料。動画講義付きで独学しやすい |
| [Modern Robotics - YouTube playlist](https://www.youtube.com/playlist?list=PLggLP4f-rq02vX0OQQ5vrCxbJrzamYDfx) | 動画（英語） | 上記の講義動画版 |

### キーワード別

| トピック | 意味 | 深掘り資料 |
|---------|------|-----------|
| **順運動学 (FK)** | 関節角度 → EE位置 の計算 | Modern Robotics Ch.4 |
| **逆運動学 (IK)** | EE目標位置 → 関節角度 の逆算 | Modern Robotics Ch.6 |
| **ヤコビアン (J)** | 関節速度 ↔ EE速度 の変換行列 | Modern Robotics Ch.5 |
| **OSC** | EEの位置+力を同時制御 | Khatib 1987 の原論文（下記） |
| **インピーダンス制御** | 環境との接触時の柔らかさを制御 | Hogan 1985 |

### OSC を深く理解する

| 資料 | 内容 |
|------|------|
| [Khatib 1987: "A Unified Approach for Motion and Force Control"](https://cs.stanford.edu/group/manips/publications/pdfs/Khatib_1987_pedestrians.pdf) | OSC の原論文。短い。 |
| [Stanford CS223A: Introduction to Robotics](https://see.stanford.edu/Course/CS223A) | Khatib 本人の講義 |
| [OSC 解説ブログ (Studywolf)](https://studywolf.wordpress.com/2013/09/17/robot-control-4-operation-space-control/) | コード付きで分かりやすい |

---

## 2. 強化学習

### 入門

| 資料 | 形式 | 内容 |
|------|------|------|
| [強化学習（第2版）三上貞芳・皆川雅章 訳（森北出版）](https://www.morikita.co.jp/books/mid/082662) | 教科書（日本語） | Sutton & Barto の日本語訳。RL のバイブル |
| [つくりながら学ぶ！深層強化学習 (小川雄太郎)](https://book.mynavi.jp/ec/products/detail/id=104994) | 教科書（日本語） | PyTorch でコード書きながら学べる。実装重視 |
| [強化学習入門 — 動的環境における適応と学習（オーム社）](https://www.ohmsha.co.jp/book/9784274228872/) | 教科書（日本語） | 数式少なめ、概念理解向け |
| [ゼロから作る Deep Learning ❹ — 強化学習編（O'Reilly Japan）](https://www.oreilly.co.jp/books/9784814400003/) | 教科書（日本語） | ゼロつく シリーズの RL 版。スクラッチ実装 |
| [Sutton & Barto: Reinforcement Learning](http://incompleteideas.net/book/the-book.html) | 教科書（英語・無料） | 原著。理論的基礎 |
| [Spinning Up in Deep RL (OpenAI)](https://spinningup.openai.com/) | Web+コード（英語） | 実装込みで学べる。PPO の解説あり |
| [David Silver RL講義](https://www.davidsilver.uk/teaching/) | 動画（英語） | DeepMind の RL 入門講義 |

### ロボット向け RL

| 資料 | 内容 |
|------|------|
| [Deep RL for Robotics (Pieter Abbeel)](https://www.youtube.com/watch?v=lYU5nq0dAQQ) | ロボット×RL の全体像 |
| [Legged Locomotion with RL (ETH Zurich)](https://leggedrobotics.github.io/rl-blindloco/) | 歩行ロボットを RL で学習する実例 |
| [Isaac Lab RL Tutorial](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/04_rl/train_rl.html) | 今使ってるフレームワークの公式チュートリアル |

### PPO（今使ってるアルゴリズム）

| 資料 | 内容 |
|------|------|
| [PPO 原論文 (Schulman 2017)](https://arxiv.org/abs/1707.06347) | 8ページ、読みやすい |
| [PPO 解説 (Lilian Weng)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) | ブログ形式で方策勾配法〜PPOまで |
| [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | 実装の細かいコツ集 |

---

## 3. 模倣学習

| 資料 | 内容 |
|------|------|
| [A Survey of Imitation Learning (2024)](https://arxiv.org/abs/2309.15824) | 模倣学習の全手法のサーベイ |
| [DAgger (Ross et al. 2011)](https://arxiv.org/abs/1011.0686) | BC の分布シフト問題を解決する古典手法 |
| [Isaac Lab Mimic ドキュメント](https://isaac-sim.github.io/IsaacLab/main/source/overview/imitation-learning/mimic.html) | 今のフレームワークで模倣学習する公式ガイド |
| [Robomimic](https://robomimic.github.io/) | ロボット模倣学習のベンチマーク。コード公開 |
| [ACT: Action Chunking with Transformers](https://tonyzhaozh.github.io/aloha/) | 最新の模倣学習手法（ALOHA で有名） |

### 模倣+RL ハイブリッド

| 資料 | 内容 |
|------|------|
| [Demo Augmented Policy Gradient (DAPG)](https://arxiv.org/abs/1709.10087) | デモで初期化 → RL で改善の代表手法 |
| [RLPD: RL with Prior Data](https://arxiv.org/abs/2302.02948) | オフラインデモ + オンラインRL |

---

## 4. Whole-Body Control（ヒューマノイド向け）

| 資料 | 内容 |
|------|------|
| [Whole-Body Control 解説 (Sentis & Khatib)](https://cs.stanford.edu/group/manips/publications/pdfs/Sentis_2005_pedestrians.pdf) | OSC をヒューマノイドに拡張 |
| [MPC for Legged Robots (MIT Cheetah)](https://arxiv.org/abs/1909.06586) | MIT Cheetah の制御。MPC の実例 |
| [RL for Humanoid Locomotion (DeepMind)](https://arxiv.org/abs/2304.13653) | RL でヒューマノイド歩行を学習 |
| [Isaac Lab - Humanoid Environments](https://isaac-sim.github.io/IsaacLab/main/source/overview/environments.html) | Unitree H1/G1 の学習環境 |

---

## 5. シミュレーション & Sim2Real

| 資料 | 内容 |
|------|------|
| [Isaac Sim 公式ドキュメント](https://docs.isaacsim.omniverse.nvidia.com/latest/) | 使ってるシミュレータ |
| [Isaac Lab 公式ドキュメント](https://isaac-sim.github.io/IsaacLab/main/) | RL環境フレームワーク |
| [Sim-to-Real: Domain Randomization (Tobin 2017)](https://arxiv.org/abs/1703.06907) | ドメインランダマイゼーションの原論文 |
| [Sim-to-Real Transfer in Robotics (Survey)](https://arxiv.org/abs/2009.13303) | Sim2Real 全体のサーベイ |
| [OpenUSD 仕様](https://openusd.org/release/index.html) | USD フォーマットの公式リファレンス |

---

## 6. このプロジェクト固有の参考

| 資料 | 内容 |
|------|------|
| [skrl ドキュメント](https://skrl.readthedocs.io/en/latest/) | 使ってる RL ライブラリ |
| [Franka Emika Panda specs](https://frankaemika.github.io/docs/) | ロボットの仕様書 |
| [PhysX 5 SDK](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/) | 物理エンジンの詳細 |

---

## 学習パス（おすすめ順）

### 最短で「動かしてる感」を得たい場合
1. Spinning Up in Deep RL → PPO の直感を掴む
2. Isaac Lab チュートリアル → 実際に環境を触る
3. OSC 解説ブログ (Studywolf) → 制御の直感を掴む

### ちゃんと理論を押さえたい場合
1. Modern Robotics (動画) → 運動学・ヤコビアン
2. Sutton & Barto 前半 → RL の基礎
3. Khatib 1987 → OSC
4. PPO 原論文 → アルゴリズム詳細

### 実機を見据える場合
1. Sim-to-Real Survey → 何が問題になるか
2. Domain Randomization 原論文 → 実用テクニック
3. Isaac Lab Sim2Real ガイド → 具体的手順
