# 模倣学習の効率化・高品質化 — Cosmos パイプライン構想

## 概要

模倣学習のデータ収集において、人間テレオペの限界（環境バリエーション不足、過酷環境の再現困難、スケーラビリティ）を NVIDIA Cosmos + FoundationPose + Isaac Sim のパイプラインで補完する構想。

特に **屋外作業（天候・風・温度変化）** のように、テレオペでは網羅できない環境条件下のデモデータ生成に有効。

---

## パイプライン全体図

```mermaid
flowchart TD
    INPUT["📥 Input<br/>作業シーン画像 + やりたいこと<br/>+ 環境変化パターン"]
    
    INPUT --> PREDICT["🎬 Cosmos Predict<br/>参照動画を生成<br/>(A100クラス/クラウド)"]
    
    PREDICT --> TRANSFER["🔄 Cosmos Transfer<br/>環境バリエーション量産<br/>雨/風/高温/低温..."]
    PREDICT --> REASON["🧠 Cosmos Reason<br/>環境条件を数値化<br/>映像→物理パラメータ"]
    PREDICT --> FPOSE["📐 MegaPose<br/>動画から3D軌道抽出<br/>(Apache 2.0, ゲーミングPC等で実行可)"]
    
    TRANSFER --> FPOSE
    REASON --> ISAACSIM
    FPOSE --> ISAACSIM["⚙️ Isaac Sim<br/>軌道をOSCで再現→トルク算出<br/>環境パラメータ適用<br/>模倣データとして記録"]
    
    ISAACSIM --> LEARN["🎓 学習<br/>テレオペ(少数・高品質)<br/>+ Cosmosデータ(大量・多環境)<br/>→ BC → RL ファインチューン"]
```

---

## 各コンポーネントの役割と特徴

### Cosmos Predict
| 項目 | 内容 |
|------|------|
| 役割 | 「上手い動作」の参照映像を生成 |
| 入力 | テキストプロンプト + シーン画像 |
| 出力 | 物理的にもっともらしい動作動画 |
| 必要GPU | A100 クラス（クラウド推奨） |
| 強み | 人間が実演しなくても「お手本」を量産 |
| 弱み | 物理的に100%正確ではない（見た目の説得力ベース） |

### Cosmos Transfer
| 項目 | 内容 |
|------|------|
| 役割 | 同じ動作を異なる環境に変換 |
| 入力 | Predict の動画 + 環境条件指示 |
| 出力 | 環境バリエーションの動画群 |
| 必要GPU | A100 クラス（クラウド推奨） |
| 強み | 1つの動作デモから多環境を自動展開 |
| 弱み | 物理パラメータの変化は映像に反映されるが数値は出ない |

### Cosmos Reason
| 項目 | 内容 |
|------|------|
| 役割 | 映像から環境条件を認識・数値化 |
| 入力 | 映像 + 質問 |
| 出力 | 環境の状態説明（テキスト/数値） |
| 必要GPU | 軽量（RTX 4060 可） |
| 強み | 映像→物理パラメータの橋渡し |
| 弱み | 正確な物理値は出せない（カテゴリ推定→テーブル参照が必要） |

### FoundationPose → MegaPose への変更

当初 FoundationPose（NVIDIA）を想定していたが、ライセンス上の制約（NVIDIA Source Code License: 研究目的のみ、商用利用不可）を考慮し、**MegaPose**（INRIA, Apache 2.0）を採用する。

| 項目 | FoundationPose | MegaPose |
|------|---------------|----------|
| ライセンス | NVIDIA Source Code License（研究のみ） | **Apache 2.0（商用OK）** |
| 精度 | BOP ベンチマーク上位 | ほぼ同等 |
| ゼロショット対応 | ✅ | ✅ |
| 必要GPU | ゲーミングPC等(RTX 4060)で可 | 同等 |
| Isaac Sim 統合 | ネイティブ | スクリプトで接続 |

将来的に商用展開する可能性を考慮し、ライセンスがクリーンな MegaPose を選択。性能差はほぼなく、パイプラインへの影響もない。

### MegaPose
| 項目 | 内容 |
|------|------|
| 役割 | 動画から物体の3D位置・姿勢を毎フレーム推定 |
| 入力 | RGB動画 + 追跡対象の3Dモデル（CAD） |
| 出力 | 6DoF 姿勢の時系列（＝ EE 軌道） |
| 必要GPU | ゲーミングPC等(RTX 4060)で可（軽量） |
| 精度 | 数mm〜1cm 程度 |
| ライセンス | Apache 2.0（商用利用可） |
| リポジトリ | https://github.com/megapose6d/megapose6d |

### Isaac Sim
| 項目 | 内容 |
|------|------|
| 役割 | 軌道→物理量変換、データの品質保証 |
| 入力 | 3D軌道 + 環境パラメータ |
| 出力 | 完全な模倣データ（観測・行動・報酬） |
| 処理 | OSC で軌道追従→トルク算出、接触力・垂れ判定 |
| 強み | 物理的に正確、数値が信頼できる |
| 弱み | 入力軌道が破綻していると失敗する（フィルタが必要） |

---

## 従来手法との比較

| | 人間テレオペのみ | MimicGen | Cosmos パイプライン |
|--|----------------|----------|-------------------|
| データ量 | 少ない（20〜50個） | 中（100〜500個） | 大（500〜5000個） |
| 環境バリエーション | 固定（やり直し面倒） | 位置バリエーション | 天候・温度・素材すべて |
| 過酷環境のデモ | ❌ 取れない | ❌ シミュ内のみ | ✅ 雨/風/高温を生成可能 |
| 物理的正確さ | ◎（直接操作） | ◎（Isaac Sim内） | ○（軌道抽出精度に依存） |
| 人手 | 多い | 少ない | 最小 |
| コスト | 時間×人件費 | GPU 費用（小） | GPU 費用（Predict が重い） |
| 向いてる場面 | 室内・制御環境 | 位置の多様性 | 屋外・環境多様性 |

---

## 具体例: ペイントローラー塗装

### Cosmos 呼び出し時のプロンプト例

#### 入力画像の説明

Cosmos Predict に渡す画像は「作業開始前のシーン」を想定:
- ロボットアーム（または人間）がローラーを持って壁の前に立っている構図
- 壁面が未塗装で見えている
- 環境条件（屋外/屋内、天候）が画像から読み取れる

#### Predict プロンプト例

**基本動作:**
```
A professional painter smoothly rolling paint on a flat concrete wall 
using a long-handled roller. Even pressure, consistent speed, 
top-to-bottom vertical strokes with slight overlap between passes.
```

**雨天:**
```
A worker painting an exterior concrete wall in light rain. 
The wall surface is slightly wet. The painter uses quick, 
light strokes to prevent dripping. Water droplets visible on the wall.
```

**高温環境:**
```
A painter working on a metal wall surface in direct sunlight, 
hot summer day. Paint dries quickly on the roller. 
Fast horizontal strokes with frequent re-loading of paint.
```

**高所作業:**
```
A painter on scaffolding at 5 meters height, painting upward 
on an exterior wall. Short controlled strokes, maintaining balance. 
Light wind causing slight body sway.
```

#### Transfer プロンプト例

基本動画から環境を変える指示:

```
# 天候バリエーション
Change the weather to heavy rain with wind from the left.
Change to overcast sky, high humidity, no direct sunlight.
Change to bright sunny day, temperature 38°C, heat shimmer visible.

# 壁面バリエーション  
Change the wall material to rough brick surface.
Change to smooth interior drywall.
Change to rusty metal surface with peeling old paint.

# 時間帯バリエーション
Change to early morning, low angle sunlight, dew on the wall.
Change to evening, artificial work lights, long shadows.
```

#### Reason 呼び出し例

生成された動画に対して環境パラメータを抽出:

```
Q: What are the environmental conditions in this video?
   Estimate: temperature, humidity, wind speed, 
   wall material, wall surface condition (wet/dry).

Q: Based on the wall material and weather conditions,
   estimate the friction coefficient and paint adhesion factor.

Q: Is the paint likely to drip in this environment? 
   What viscosity adjustment would be needed?
```

### 例1: 雨の中の外壁塗装

```
Input:
  画像: コンクリート外壁
  動作: ローラーで上から下にストローク
  環境: 雨、気温18°C、風速2m

Predict: 雨の中で職人が壁を塗る動画を生成
Transfer: 小雨→大雨→霧雨 のバリエーション
Reason: 「雨」→ 摩擦×0.6、粘度×0.7、付着力×0.5
FoundationPose: ローラーの軌道抽出（上→下、速度0.3m/s）
Isaac Sim: パラメータ設定、軌道追従、データ記録

結果: 「雨の日は速めにストロークしないと垂れる」を学習可能
```

### 例2: 炎天下の鉄壁塗装

```
Input:
  画像: 工場の鉄製外壁
  動作: 横方向にストローク
  環境: 晴天、気温38°C、直射日光

Predict: 暑い屋外で作業者が鉄壁を塗る動画
Transfer: 朝(25°C)→昼(38°C)→夕方(30°C)
Reason: 「38°C鉄壁」→ 粘度×0.6、乾燥速度×2.0、壁面温度60°C
FoundationPose: 横ストロークの軌道抽出
Isaac Sim: 高温パラメータ、乾燥モデル追加

結果: 「暑い日は薄く速く塗らないとムラになる」を学習可能
```

### 例3: 高所足場での作業

```
Input:
  画像: 足場上からの壁面
  動作: 上向きにローラーを持ち上げて塗る
  環境: 高所（5m）、微風

Predict: 足場の上で上向きに塗る動画
Transfer: 無風→微風→強風
Reason: 「高所微風」→ 姿勢不安定性パラメータ、風外力
FoundationPose: 上向きストロークの軌道（通常と異なる角度）
Isaac Sim: 足場の揺れモデル追加、風外力追加

結果: 「高所では安定した体勢で短いストロークが有効」を学習可能
```

---

## 実現に向けての技術的課題

| 課題 | 難易度 | 対策 |
|------|--------|------|
| Predict の動作品質 | 中 | プロンプトエンジニアリング + 複数生成から選別 |
| FoundationPose の精度 | 中 | ローラーの CAD モデルを用意して精度向上 |
| 環境→物理値変換テーブルの構築 | 低〜中 | 塗料メーカー技術データ + 材料工学の既知値 |
| 破綻軌道のフィルタリング | 低 | Isaac Sim 内で追従誤差が閾値超えたら除外 |
| パイプラインの自動化 | 中 | スクリプト化（Predict→Pose→Sim を一気通貫） |
| Predict のGPUコスト | 高 | クラウドスポットインスタンス活用 |

---

## ロードマップ上の位置づけ

```
Phase 1: アーム + 簡易RL（今ここ）
Phase 2: OSC化 + テレオペ模倣学習
Phase 3: Cosmos パイプライン検証 ← この構想
Phase 4: 大規模データ生成 + RL ファインチューン
Phase 5: Sim2Real
```

### Phase 3 での検証ステップ

1. **PoC（1つの環境で試す）**
   - Predict で「室内で壁を塗る」動画1本生成
   - FoundationPose で軌道抽出
   - Isaac Sim で再現 → データとして使えるか評価

2. **バリエーション検証**
   - Transfer で3環境に展開
   - 各環境のデータで学習 → 汎化性能を確認

3. **スケール検証**
   - 50〜100パターン生成
   - テレオペデータとの混合学習
   - 性能比較（テレオペのみ vs テレオペ+Cosmos）

---

## まとめ

- **Cosmos パイプラインの最大の価値**: テレオペでは再現困難な環境条件（天候・温度・風）のデモデータを自動生成
- **屋外作業タスクで特に有効**: 制御不能な環境変数が多いほど、このパイプラインの意味が増す
- **精度はテレオペに劣るが、量とバリエーションで補える**: 少数の高品質テレオペ + 大量の Cosmos データのハイブリッドが最適解
- **必要なのは各ツールの「繋ぎ」**: 個々のコンポーネントは実証済み。パイプライン化と品質フィルタが実装のポイント
