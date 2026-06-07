# Third-Party Licenses

本プロジェクトが依存するライブラリ・ツールのライセンス一覧。

## 実行に必要なもの

| ライブラリ | ライセンス | 商用利用 | 備考 |
|-----------|----------|---------|------|
| Isaac Sim 5.1.0 | [NVIDIA Omniverse License](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) | 条件付き | 開発・研究は無料。商用展開は要確認 |
| Isaac Lab 2.3.2 | BSD-3-Clause | ✅ | NVIDIA が管理するOSS |
| PyTorch 2.7.0 | BSD-3-Clause | ✅ | |
| skrl 2.1.0 | MIT | ✅ | RL ライブラリ |
| gymnasium | MIT | ✅ | OpenAI Gym 後継 |
| numpy | BSD-3-Clause | ✅ | |
| h5py | BSD-3-Clause | ✅ | |

## 開発ツール

| ツール | ライセンス | 商用利用 | 備考 |
|--------|----------|---------|------|
| Miniforge (conda) | BSD-3-Clause | ✅ | conda-forge チャンネルも制限なし |
| Python 3.11 | PSF License | ✅ | |
| Git | GPL-2.0 | ✅ | ツール利用は制約なし |

## 将来的に使用予定

| ツール | ライセンス | 商用利用 | 備考 |
|--------|----------|---------|------|
| NVIDIA Cosmos | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | 条件付き | オープンだが NVIDIA 利用規約に従う |
| FoundationPose | [NVIDIA Source Code License](https://github.com/NVlabs/FoundationPose/blob/main/LICENSE) | 研究目的のみ | 商用利用は要問合せ |
| Robomimic | MIT | ✅ | 模倣学習フレームワーク |

## 注意事項

- **本リポジトリのコード**: MIT License（自由に利用可）
- **Isaac Sim を動かすこと自体**: NVIDIA EULA への同意が必須（初回起動時に承諾）
- **Isaac Lab のコード**: BSD-3-Clause なので改変・再配布自由
- **学習済みモデル (.pt)**: 本リポジトリの MIT に従う（Isaac Sim なしでも推論可能）
- **Cosmos / FoundationPose**: 研究利用は自由だが、商用展開時は NVIDIA のライセンス確認が必要

## ライセンス互換性まとめ

```
MIT（本リポジトリ）
 └── 依存: BSD-3 (PyTorch, Isaac Lab, numpy, h5py) → 互換 ✅
 └── 依存: MIT (skrl, gymnasium) → 互換 ✅
 └── 実行時: NVIDIA EULA (Isaac Sim) → コードの再配布には影響なし、実行時に同意が必要
```

研究・学習・プロトタイプ開発ではライセンス上の問題は発生しません。
商用展開時は Isaac Sim と Cosmos/FoundationPose の利用条件を別途確認してください。
