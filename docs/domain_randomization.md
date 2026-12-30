# HSR Domain Randomization（ドメインランダマイゼーション）ガイド

Genesis 1.4.5 上で動作する Toyota Human Support Robot（HSR）のシミュレーション環境向けに、カメラ画像の視覚ドメインランダマイゼーション（Visual DR）および物体把持・移動台車を対象とした物理ドメインランダマイゼーション（Physics DR）を統合した機能ガイドです。

全パラメータ名・変動範囲・制約事項のリファレンスは [domain_randomization_params.md](domain_randomization_params.md) を参照してください。

---

## 1. 概要

本機能は `hsr_genesis.domain_randomization` パッケージとして提供され、以下の構成から成ります。

- **YAML 設定・分布・トリガ基盤** (`config.py`): `uniform` / `log_uniform` / `normal` / `choice` / `constant` の各分布、エピソードリセット時 (`on_reset`)・一定ステップ間隔 (`every_n_steps`)・確率的適用 (`probability`)・手動適用 (`manual`)、決定論的シード、適用パラメータのスナップショット出力をサポート。
- **シームレス テクスチャライブラリ** (`textures.py`): BSD-3-Clause 準拠の Pure NumPy プロシージャル生成（9 種：木目・タイル・チェッカー・ストライプ・大理石・ノイズ・布・ブラシ金属・コンクリート）に加え、任意の外部 CC0 画像ディレクトリ読込に対応。
- **視覚 DR エンジン**
  - **OpenGL Rasterizer** (`visual_rasterizer.py`): シーン再構築なしで照明（方向/位置/色/強度）、環境光、背景色、各物体の PBR 材質（色・roughness・metallic）・テクスチャを動的にランダム化。UV 欠損プリミティブ（`gs.morphs.Box` 等）にはシームレスな box-projected UV を自動補完。
  - **RayTracer / LuisaRender** (`visual_raytracer.py`): 光源・材質とネイティブのシャッター露光をランダム化。導入方法は 3.1.1 節を参照。
  - **BatchRenderer / gs-madrona** (`visual_batch_renderer.py`): `use_rasterizer=True`（Genesis 既定）上で、事前登録マテリアル／テクスチャプール（`geom_mat_ids`）と per-env 照明を高速並列ランダム化。RTX 5060 Ti 実測で 4 env 再初期化 `0.67 ms`、描画 `4.12 ms`（640×480、10 回連続 VRAM 増分 0.0 MB）。
- **物理 DR エンジン** (`physics.py`): `RigidOptions(batch_links_info=True, batch_dofs_info=True, batch_joints_info=True)` による GPU 並列 per-env ランダム化に対応。把持対象物（質量・重心・摩擦比・初期姿勢摂動）、指先・駆動輪・床面摩擦比、台車積載質量／重心、アーム・グリッパー・台車関節の PD ゲイン・減衰・摩擦損失・アーマチュア・トルク制限を統合制御。
- **統合マネージャ** (`manager.py`): `DomainRandomizer` が視覚・物理 DR を YAML 設定から一括管理。汎用テスト/RL アリーナと WRS2020 Gazebo アリーナ (`spawn_sdf_world`) の両方に適用可能。

---

## 2. 導入・セットアップ

本リポジトリは `genesis-world==1.4.5` に固定されています。`.venv` を作成し、サブモジュールを展開してください。

```bash
git clone https://github.com/icsl-aist/hsr-genesis.git
cd hsr-genesis
git submodule update --init --recursive

python3.12 -m venv .venv
.venv/bin/pip install -e . pytest pillow opencv-python gs-madrona==0.0.10
```

動作確認（カメラ描画基盤テスト）：

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_camera_lighting.py -v -rs
```

---

## 3. 検証サンプルの実行方法

### 3.1 カメラ画像の視覚 DR データ生成（Rasterizer / BatchRenderer / WRS2020）

汎用テーブル環境（Rasterizer 完全動的 DR）：

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py \
  --backend rasterizer --n-samples 6 --output-dir /tmp/hsr_dr_verify/visual_rasterizer
```

並列 GPU 描画（BatchRenderer 4 env 同時 DR）：

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py \
  --backend batch_renderer --n-envs 4 --n-samples 2 --output-dir /tmp/hsr_dr_verify/visual_batch
```

WRS2020 Gazebo アリーナ適用：

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/generate_visual_dataset.py \
  --backend rasterizer --wrs2020 --config configs/domain_randomization/wrs2020_visual.yaml \
  --n-samples 4 --output-dir /tmp/hsr_dr_verify/visual_wrs2020
```

各出力ディレクトリに `head_grid.png`、`hand_grid.png`、および画素 L1 多様性指標・レイテンシ・適用パラメータを記録した `metadata.json` が保存されます。個別フレームも保存する場合は `--save-frames` を付けてください。

### 3.1.1 RayTracer の光・材質・モーションブラー

`gs.Scene(renderer=gs.renderers.RayTracer(...))` を使い、ビルド後に通常の
`DomainRandomizer` にカメラとエンティティ名を渡します。
[実行例](../examples/domain_randomization/raytracer_motion_blur.py)と
[設定例](../configs/domain_randomization/raytracer.yaml)では箱の移動、停止、カメラの移動、
再抽選、復元を比較できます。Madrona の RT モードとは別のバックエンドです。

```bash
PYTHONPATH=src:.venv/luisa-shutter/bin .venv/bin/python \
  examples/domain_randomization/raytracer_motion_blur.py --output-dir /tmp/hsr_raytracer
```

**必要なビルド**　光・色柄だけなら通常版 LuisaRenderPy で
`visual.motion_blur.enabled: false` を指定できます。ネイティブブラーには
[追加パッチ](../patches/luisarender-shutter.patch)が必要です。Genesis 1.4.5 用の
`Alif-01/LuisaRender` の下記リビジョンで検証しています。
CUDA、OptiX、CMake、C++20 コンパイラ等を同リポジトリの BUILD.md に従って準備してください。
以下は新規ビルドの例です。Python 拡張と描画プラグインを同じビルドから読み込んでください。

```bash
.venv/bin/pip install pybind11
git clone https://github.com/Alif-01/LuisaRender.git .venv/LuisaRender
git -C .venv/LuisaRender checkout ac034080af1f537f4243bfa4914dd27adbca3589
git -C .venv/LuisaRender submodule update --init --recursive
git -C .venv/LuisaRender apply "$PWD/patches/luisarender-shutter.patch"
cmake -S .venv/LuisaRender -B .venv/luisa-shutter -DCMAKE_BUILD_TYPE=Release \
  -DLUISA_COMPUTE_ENABLE_CUDA=ON -DPYBIND11_FINDPYTHON=ON \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" -Dpybind11_DIR="$(.venv/bin/python -m pybind11 --cmakedir)"
cmake --build .venv/luisa-shutter --target LuisaRenderPy -j 4
```

**適用範囲とコスト**

- シーン全体で照明・材質・シャッター設定を共有します。抽選時に LuisaRender の描画シーンを再構築するため、通常は `on_reset` を使います。物理状態は維持します。未パッチ版では Luisa のグローバルコンテキストも再初期化するため、同時に使う RayTracer シーンは一つにしてください。
- `lighting.directional` は既存の発光体を原点の周囲に移動します。`point` のみ有効なら全光源で XYZ を抽選し、両方有効なら先頭が directional、2 個目以降が point です。光源の個数と形状は維持します。環境光・背景色は変更しません。
- `objects` と `environment` は剛体・キネマティック物体の拡散色、柄、粗さ、対応材質の金属度を変更します。UV がなければボックス投影を使います。
- シャッターは現在時刻までの区間をサンプルします。直近 2 時点のカメラと剛体の位置・回転を補間し、各時刻の光線を LuisaRender 内で積算します。過去の姿勢がない初回は静止扱いです。前回の姿勢より古い区間は前回の姿勢に固定します。粒子・変形メッシュ、深度・セグメンテーションはブラー対象外です。
- `dr.on_reset()` を各エピソードの先頭で呼んで履歴を消してください。抽選値は `dr.last_state["visual"]["raytracer"]` で確認できます。シードは DR パラメータを制御します。シャッター区間内のサンプル時刻は LuisaRender 内の乱数で決まります。

### 3.2 物体把持の物理 DR 検証

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/verify_grasp_dr.py \
  --n-envs 8 --object ycb_061_foam_brick --output-json /tmp/hsr_dr_verify/grasp_verify.json
```

8 env 並列の制御アブレーション（標準・軽量・重量・物体のみ低摩擦・指先連動低摩擦・高摩擦・弱アーム kp・弱グリッパー力制限）および `configs/domain_randomization/grasp_physics.yaml` によるランダム化把持の両方を実行します。

### 3.3 移動台車の物理 DR 検証

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/verify_base_dr.py \
  --n-envs 8 --output-json /tmp/hsr_dr_verify/base_verify.json
```

前進（0.3 m/s × 2 s）＋旋回（0.6 rad/s × 2 s）指令のもとで、駆動輪摩擦・床面摩擦（キャスタ抵抗）・積載質量・`kv`・トルク制限・減衰・摩擦損失の影響を並列比較します。

### 3.4 統合デモ（視覚＋物理 DR）

```bash
PYTHONPATH=src .venv/bin/python examples/domain_randomization/integrated_dr_demo.py \
  --config configs/domain_randomization/default.yaml --no-viewer --episodes 2 \
  --steps-per-episode 30 --output-dir /tmp/hsr_dr_verify/integrated
```

---

## 4. YAML 設定と Python API の使い方

同梱プリセット（`configs/domain_randomization/`）：

| ファイル | 用途 |
|---|---|
| `default.yaml` | 視覚＋把持＋移動台車の統合 DR 標準設定 |
| `visual_only.yaml` | カメラ画像・照明・テクスチャのみ |
| `grasp_physics.yaml` | 把持対象物・アーム・グリッパーの物理 DR |
| `base_physics.yaml` | 移動台車・床面摩擦・積載質量の物理 DR |
| `wrs2020_visual.yaml` | WRS2020 アリーナのエンティティ名を対象にした視覚 DR |

### 4.1 最小構成（Rasterizer / 物理 DR）

```python
import genesis as gs
from hsr_genesis.domain_randomization import DomainRandomizationConfig, DomainRandomizer

cfg = DomainRandomizationConfig.from_yaml("configs/domain_randomization/default.yaml")
# scene.build() 後に初期化
dr = DomainRandomizer(
    scene=scene,
    config=cfg,
    hsr=hsr,
    entities={"floor": floor, "target_object": obj, "back_wall": wall},
    cameras=sensors,
    seed=0,
)

snapshot = dr.on_reset()     # mode: on_reset のブロックを適用
dr.on_step(step)             # mode: every_n_steps のブロックを適用
dr.randomize(visual=True, physics=False)  # 明示的な手動適用
dr.restore_nominal()         # 初期状態へ復元
```

### 4.2 BatchRenderer を使う場合

`scene.build()` **前** に `DomainRandomizer.vis_lights(cfg)` と `DomainRandomizer.prepare_scene(cfg)` を使用してマテリアル／テクスチャプールとライトスロットを登録します。

```python
vis_options = gs.options.VisOptions(lights=DomainRandomizer.vis_lights(cfg))
# scene, entities, URDFSensorManager(camera_backend="batch_renderer") を追加後:
with DomainRandomizer.prepare_scene(cfg):
    scene.build(n_envs=4, env_spacing=(4.0, 4.0))
```

### 4.3 外部 CC0 テクスチャディレクトリの追加

本リポジトリには第三者著作物の画像アセットを同梱せず、Pure NumPy 生成テクスチャを内蔵しています。実写に近いテクスチャを使う場合は、CC0 ライセンス素材（例：Poly Haven / ambientCG）を任意ディレクトリに配置し、YAML の `external_dirs` に指定してください。

```yaml
visual:
  textures:
    resolution: 256
    procedural_patterns: [wood, tile, concrete]
    variants_per_pattern: 2
    external_dirs:
      - /path/to/cc0_textures
```

対応拡張子：`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`。指定解像度へ自動リサイズ（RGBA 変換）されます。

---

## 5. バックエンド比較と技術的な制約事項

| 項目 | OpenGL Rasterizer | BatchRenderer (`gs-madrona 0.0.10`) |
|---|---|---|
| 並列 per-env 異なる照明／外観 | 非対応（シーン共有・逐次描画） | **対応**（`use_rasterizer=True`） |
| 方向光・点光源（方向/位置/色/強度） | 対応 | 強度/色は完全 per-env。方向光の影方向は `gs-madrona 0.0.10` で env 0 が他 env へ共有され、点光源位置 `pos` は無効 |
| `ambient_light` / `bg_color` | 対応 | 非対応（背景空色は黒固定。壁面で背景 DR を推奨） |
| テクスチャ / 色ランダム化 | 動的切替・連続色・`roughness`/`metallic` | 事前プール `geom_mat_ids` 切替（`roughness`/`metallic` 連続変更・`geom_rgb` は非対応） |
| RT モード（`use_rasterizer=False`） | — | 非対応（本検証環境で暗色固定となるため `use_rasterizer=True` 必須） |
| `gs.morphs.Box` の UV 欠損 | 自動補完（シームレス box UV） | 自動補完（プール登録時に UV 注入） |

`prepare_batch_renderer` は `gs-madrona 0.0.10` の `mat_textures` バッファ確保不具合（`render_ctx.cpp:1700`）を回避するため、マテリアル 0 のテクスチャ参照列を自動パディングし、プロシージャルおよび外部テクスチャプールを任意サイズで登録可能にしています。

### 物理 DR に関する Genesis 1.4.5 の注意点

1. **接触摩擦ブレンド則**: Genesis は 2 物体間の摩擦を `max(friction_a, friction_b)` で計算します。HSR 指先摩擦が `1.0` のままだと対象物の低摩擦化が打ち消されるため、`grasp_physics.yaml` / `default.yaml` では `couple_gripper_friction: true` を既定としています。
2. **重心変更（`set_links_COM`）**: 単一リンク URDF（YCB 等）はロード時に `align=False` の指定が必要です。未指定の場合、`strict_com: false` では警告を出してスキップし、`strict_com: true` では例外を送出します。HSR 本体は `base_link` が `base_footprint` に統合されますが、`base_footprint` への `set_links_COM` はそのまま動作します。
3. **バッチ物理パラメータ**: per-env で質量・重心・PD ゲイン・減衰等を変えるには `RigidOptions(batch_links_info=True, batch_dofs_info=True, batch_joints_info=True)` を有効にしてください。無効時は警告のうえ全 env 共通値として適用されます（`friction_ratio` は常に per-env 対応）。
4. **グリッパーのトルク上限とばね関節制御**: `HSRRigidEntity._hsr_apply_default_gains()` は `hand_motor_joint` の `force_range` を URDF の `100 Nm` から `±2.0 Nm` へ上書きし、`hand_l/r_spring_proximal_joint` に `kp=100.0 N·m/rad`・`kv=10.0`・`force_range=±7.0 Nm` を設定したうえで目標角 `0 rad` の PD 制御を維持します（`scene.reset()` で `ctrl_mode` が `FORCE` に戻るため、軌跡ステップおよびグリッパー指令時に自動で再適用されます）。

---

## 6. テスト実行

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_dr_config.py \
  tests/test_dr_textures.py \
  tests/test_dr_visual_rasterizer.py \
  tests/test_dr_visual_batch_renderer.py \
  tests/test_dr_physics.py \
  tests/test_dr_integrated.py \
  -v -rs
```

---

## 7. ライセンス確認・サードパーティ表記

| 構成要素 | ライセンス | 備考 |
|---|---|---|
| `hsr-genesis`（`domain_randomization` 実装・プロシージャルテクスチャ生成コード含む） | **BSD-3-Clause** | [LICENSE.txt](../LICENSE.txt) |
| `genesis-world==1.4.5` | **Apache-2.0** | [LICENSE.genesis.txt](../LICENSE.genesis.txt) |
| `data/tmc_wrs_gazebo`（Git サブモジュール） | **The Clear BSD License** | Copyright (c) 2020 TOYOTA MOTOR CORPORATION（`data/tmc_wrs_gazebo/LICENSE.txt`） |
| `data/urdf/hsrb_meshes`（Git サブモジュール） | **CC BY-NC-ND 4.0** | 未改変サブモジュール参照。**非商用（NC）・改変禁止（ND）** 条件に注意してください（`data/urdf/hsrb_meshes/LICENSE.txt`）。 |
| 外部テクスチャ（利用者配置） | **CC0 1.0 推奨** | リポジトリには未同梱。OSS 再配布時は利用素材のライセンスを別途確認してください。 |
