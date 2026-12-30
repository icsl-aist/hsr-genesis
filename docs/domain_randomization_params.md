# Domain Randomization パラメータリファレンス

`hsr_genesis.domain_randomization` の YAML スキーマで設定可能な全パラメータ、分布指定方法、既定変動範囲、適用対象および制約事項を一覧化しています。

---

## 1. 共通：値指定（`RangeSpec`）とトリガ（`TriggerConfig`）

### `RangeSpec` 書式

- **スカラー（定数）**: `1.5` → `constant(value=1.5)`
- **2 要素リスト（一様分布）**: `[0.2, 0.8]` → `uniform(low=0.2, high=0.8)`
- **辞書形式**:
  - `uniform`: `{distribution: uniform, low: ..., high: ...}`（`low <= high`）
  - `log_uniform`: `{distribution: log_uniform, low: ..., high: ...}`（`0 < low <= high`）
  - `normal`: `{distribution: normal, mean: ..., std: ..., clip_low: ..., clip_high: ...}`（`std >= 0`）
  - `choice`: `{distribution: choice, choices: [...]}`（空リスト不可）
  - `constant`: `{distribution: constant, value: ...}`

### `TriggerConfig`

| YAML キー | 型 | 既定値 | 説明 |
|---|---|---|---|
| `mode` | `str` | `on_reset` | `on_reset` / `every_n_steps` / `manual` |
| `interval_steps` | `int` | `1` | `every_n_steps` 時の適用間隔（`>= 1`） |
| `probability` | `float` | `1.0` | トリガ発火確率 `[0.0, 1.0]` |
| `enabled` | `bool` | `true` | トリガの有効・無効 |

---

## 2. 視覚ドメインランダマイゼーション（`visual:`）
RayTracer では既存の発光体の位置を方向角または XYZ で指定します。光源の割り当てとネイティブシャッターのビルド手順は[ガイド 3.1.1 節](domain_randomization.md)を参照してください。

| YAML キー | 単位 | 既定範囲（コード既定） | 対応バックエンド | 備考・制約 |
|---|---|---|---|---|
| `visual.enabled` | bool | `true` | 全方式 | 視覚 DR 全体の有効・無効 |
| `visual.backend` | enum | `auto` | 全方式 | `auto` / `rasterizer` / `batch_renderer` / `raytracer` |
| `visual.motion_blur.enabled` | bool | `false` | RayTracer | ネイティブシャッターを有効化。追加ビルドが必要 |
| `visual.motion_blur.shutter_steps` | RangeSpec | `[0.2, 1.0]` | RayTracer | 露光時間をシミュレーションステップ単位で抽選。0 で無効 |
| `visual.motion_blur.samples` | int | `8` | RayTracer | 時間方向のサンプル数。2 以上、カメラの spp が上限 |
| `visual.lighting.enabled` | bool | `true` | 全方式 | 照明 DR の有効・無効 |
| `visual.lighting.directional.enabled` | bool | `true` | 全方式 | 平行光源（slot 0） |
| `visual.lighting.directional.azimuth_deg` | deg | `[0.0, 360.0]` | 全方式 | 光源方位角 |
| `visual.lighting.directional.elevation_deg` | deg | `[25.0, 85.0]` | 全方式 | 光源仰角（下向き放射） |
| `visual.lighting.directional.intensity` | — | `[1.0, 5.0]` | 全方式 | 平行光源強度 |
| `visual.lighting.directional.color_rgb` | `[0,1]^3` | `[[0.75,1], [0.75,1], [0.75,1]]` | 全方式 | 平行光源色 |
| `visual.lighting.point.enabled` | bool | `false` | 全方式 | 点光源（BatchRenderer は `vis_lights(cfg)` 必須） |
| `visual.lighting.point.pos_x` | m | `[-1.5, 1.5]` | Rasterizer・RayTracer | `gs-madrona 0.0.10` BatchRenderer では `pos` 変化無効（`color`/`intensity` のみ有効） |
| `visual.lighting.point.pos_y` | m | `[-1.5, 1.5]` | Rasterizer・RayTracer | 同上 |
| `visual.lighting.point.pos_z` | m | `[0.8, 2.5]` | Rasterizer・RayTracer | 同上 |
| `visual.lighting.point.intensity` | — | `[0.0, 2.5]` | 全方式 | 点光源強度 |
| `visual.lighting.point.color_rgb` | `[0,1]^3` | `[[0.6,1], [0.6,1], [0.6,1]]` | 全方式 | 点光源色 |
| `visual.lighting.ambient_rgb` | `[0,1]^3` | `[[0.08,0.35], ...]` | Rasterizer のみ | BatchRenderer では非対応 |
| `visual.lighting.background_rgb` | `[0,1]^3` | `[[0.04,0.85], ...]` | Rasterizer のみ | BatchRenderer は空背景黒固定 |
| `visual.textures.resolution` | px | `256` | 全方式 | `>= 8`（正方 RGBA uint8） |
| `visual.textures.procedural_patterns` | list | 全 9 種 | 全方式 | `checkerboard`, `wood`, `stripes`, `tile`, `marble`, `noise`, `fabric`, `brushed_metal`, `concrete` |
| `visual.textures.variants_per_pattern` | int | `2` | 全方式 | パターンあたりの生成枚数 |
| `visual.textures.external_dirs` | list | `[]` | 全方式 | 外部 CC0 画像フォルダ（`.png/.jpg/.jpeg/.bmp/.webp`） |
| `visual.textures.solid_color_pool_size` | int | `16` | BatchRenderer | 事前登録ソリッドカラープール数 |

### エンティティ外観ルール（`visual.objects[]` / `visual.environment[]`）

| YAML キー | 単位 | 既定範囲 | 対応バックエンド | 備考・制約 |
|---|---|---|---|---|
| `target` | glob | （必須） | 全方式 | エンティティ名（`fnmatch` パターン、例: `wrc_container_*`, `*wall*`） |
| `enabled` | bool | `true` | 全方式 | ルールの有効・無効 |
| `color_rgb` | `[0,1]^3` | `[[0.15,1], ...]` | 全方式 | BatchRenderer はプール内の最近傍色へ割当 |
| `roughness` | `[0.04,1]` | `[0.1, 0.95]` | Rasterizer・RayTracer | BatchRenderer では非対応 |
| `metallic` | `[0,1]` | `[0.0, 0.8]` | Rasterizer・RayTracer | BatchRenderer では非対応 |
| `texture_probability` | `[0,1]` | `0.7` | 全方式 | テクスチャ適用確率（残りは単色） |
| `texture_patterns` | list | `[]` | 全方式 | 空リストは全テクスチャ（外部含む）を対象 |
| `uv_scale` | — | `1.0` | Rasterizer・RayTracer | UV 補完時のタイル倍率。RayTracer では既存 UV にも適用 |

---

## 3. 物理ドメインランダマイゼーション（`physics:`）

### 3.1 把持・周辺対象物（`physics.objects[]`）

| YAML キー | 単位 | `default.yaml` / `grasp_physics.yaml` 範囲 | 制約・注意点 |
|---|---|---|---|
| `target` | glob | `target_object` | エンティティ名パターン（`hsr` / `floor` は自動除外） |
| `mass` | kg | `log_uniform [0.05, 1.2]` / `[0.05, 1.5]` | `mass_scale` と排他。下限 `1e-3 kg` |
| `mass_scale` | 倍率 | 未指定（任意） | 初期質量に対する倍率 |
| `com_offset_xyz` | m (×3) | `[-0.015,0.015], [-0.015,0.015], [-0.01,0.01]` | 単一リンク URDF は `align=False` 必須 |
| `friction_ratio` | 倍率 | `[0.25, 2.0]` / `[0.15, 2.5]` | `[0.01, 5.0]` にクリップ |
| `couple_gripper_friction` | bool | `true` | `max(fric_a, fric_b)` 回避のため指先リンクも連動 |
| `strict_com` | bool | `false` | `true` 時は `align=True` で例外送出 |
| `pos_jitter_xyz` | m (×3) | `[-0.03,0.03], [-0.04,0.04], [0,0]` | 初期位置に対する摂動 |
| `yaw_jitter_rad` | rad | `[-0.5, 0.5]` / `[-0.4, 0.4]` | 初期姿勢 Z 軸回転摂動 |

### 3.2 HSR 把持ロボット（`physics.grasp_robot:`）

| YAML キー | 対象リンク / 関節 | 備考 |
|---|---|---|
| `finger_friction_ratio` | `hand_l/r_finger_tip_frame`, `hand_l/r_distal_link` | `couple_gripper_friction=true` の対象物がある場合は連動値を優先 |
| `arm_joints` | `arm_lift_joint`, `arm_flex_joint`, `arm_roll_joint`, `wrist_flex_joint`, `wrist_roll_joint` | `kp_scale`, `kv_scale`, `damping`, `frictionloss`, `armature`, `force_limit_scale` |
| `gripper_motor` | `hand_motor_joint` | 既定 `kp=10.0`、`force_range=±2.0 Nm`（URDF 既定 `100 Nm` を上書き）。`force_limit_scale` は `grasp_physics.yaml` で `[0.2, 1.4]`、`default.yaml` で `[0.3, 1.3]` |
| `gripper_springs` | `hand_l/r_spring_proximal_joint` | 既定 `kp=100.0 N·m/rad`、`kv=10.0`、`force_range=±7.0 Nm`、目標角 `0 rad` の PD 制御で受動ばねを模擬。把持力推定の既定値は `hand_spring_coeff=100.0`、`arm_length=0.07 m` |

### 3.3 HSR 移動台車（`physics.mobile_base:`）

| YAML キー | 単位 | 対象 / `base_physics.yaml` 範囲 | 制約・注意点 |
|---|---|---|---|
| `wheel_friction_ratio` | 倍率 | `base_r/l_drive_wheel_link` / `[0.05, 1.8]` | 駆動輪基準摩擦 `1.0` に対する倍率 |
| `floor_friction_ratio` | 倍率 | `Plane` 床面 / `[0.5, 20.0]` | 床面基準摩擦 `0.01` に対する倍率。大値ではキャスタ抵抗が増加 |
| `payload_mass_kg` | kg | `base_footprint`（未存在時 `base_link`） / `[0.0, 30.0]` | 基準質量への加算 |
| `base_com_offset_xyz` | m (×3) | `base_footprint` / `[-0.05,0.05], [-0.05,0.05], [0,0.06]` | 基準重心への加算 |
| `drive_wheels` | `JointGroupDRConfig` | `base_r/l_drive_wheel_joint` | `kp_scale`, `kv_scale`, `damping`, `frictionloss`, `armature`, `force_limit_scale` |
| `steer_joint` | `JointGroupDRConfig` | `base_roll_joint` | 同上 |

### `JointGroupDRConfig` 各キー

| キー | 単位 | 意味 |
|---|---|---|
| `enabled` | bool | グループの有効・無効 |
| `joints` | list[str] | 空時は各グループの既定 HSR 関節を使用 |
| `kp_scale` | 倍率 | 初期 `kp` に対する倍率（下限 `1e-4`） |
| `kv_scale` | 倍率 | 初期 `kv` に対する倍率（下限 `1e-4`） |
| `damping` | N·m·s/rad 等 | 関節粘性減衰（絶対値、`>= 0`） |
| `frictionloss` | N·m / N | 関節クーロン摩擦損失（絶対値、`>= 0`） |
| `armature` | kg·m² / kg | 関節ロータイナーシャ（絶対値、`>= 0`） |
| `force_limit_scale` | 倍率 | 初期 `force_range` 上下限への倍率（下限 `1e-4`） |
