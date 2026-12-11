# PI0.5 BF16 on Ascend 910B

This branch contains the PI0.5 BF16 implementation validated on Ascend
910B4-1 with CANN 9.0.0. On NPU 0, two independent graph-mode benchmark
runs measured **43.019 ms** and **43.169 ms** p50. Each run used batch 1,
three views, 183 valid tokens, 10 Euler steps, 10 warmups and 100 timed samples.

Timing starts with prepared patches, tokens and noise on the host and ends
when `VlaRuntime::infer_host_f32` returns actions to the host. RGB-to-patch
conversion runs before timing.

Model loading computes the action expert's BF16 modulation for every timestep
in the fixed Euler schedule. The loaded model retains those tensors for both
eager inference and graph replay. On Ascend 910B, loading also packs the
language prefix's BF16 gate/up matrices of shape [2048, 32768] into FRACTAL_NZ.
The prefix MLP reuses these weights with `aclnnMatmulWeightNz` before GeGLU.
The 768-row vision path also uses load-time FRACTAL_NZ packing for its BF16
QKV, FC1, and FC2 matrices. The 951-row language prefix uses a packed down
projection and the 50-row action path uses a packed attention output
projection and gate/up projection. The vision attention output, language QKV
and attention output, and action down projections use a transposed ND weight
prepared at load time for those same row counts. These projections retain
their original ND weights for other input shapes.

Set `PI05_INPUTS` to the input fixture directory on the device. It must contain
the checkpoint under `checkpoint/` and the image, token, noise and reference
files listed below. The build uses the CANN Ascend C toolchain, CMake and the
CATLASS headers shipped with CANN 9.0.0.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
: "${PI05_INPUTS:?Set PI05_INPUTS to the fixture directory}"
cargo build --release -p apxinf-model \
  --features ascend,apxinf-ascend/action-qkv-rope-910b --example pi05_ascend_bench
"${CARGO_TARGET_DIR:-target}/release/examples/pi05_ascend_bench" "$PI05_INPUTS/checkpoint" \
  --device 0 --model-variant bf16 --token-count 183 --warmup 10 --iterations 100 \
  --image-input patches --images-u8 "$PI05_INPUTS/images_u8.bin" \
  --token-ids-u32le "$PI05_INPUTS/tokens183.bin" \
  --noise-bf16-u16le "$PI05_INPUTS/noise_bf16_u16le.bin" \
  --reference-actions-f32 "$PI05_INPUTS/reference-actions.f32" --max-rel-l2 0.05 --max-abs-error 0.05
```

The QKV launch writes rotated Q and K
and unmodified V, including the K/V cache offset, for the BF16 50-row action projection. On the 910B4-1, a Cube-only GEMM
uses load-time packed QKV weights and writes row-major BF16 for the separate
RoPE and cache append. The adaptive RMSNorm launch takes BF16 50 × 1024 tensors
and writes both the gated residual and its normalized and modulated value.
This feature also enables a BF16 action attention path for 50 tokens, 8 query
heads, one KV head, head dimension 256, and 1001 valid KV rows. It flattens the queries into 400
rows and uses two GEMMs with an Ascend C scaled softmax. For a 951-row prefix,
cache reservation copies K and V into 1024 physical rows and clears the suffix.
RoPE appends the 50 action rows at offset 951 on every Euler step. The softmax
reduces over 1001 keys in FP32 and zeroes the trailing probabilities before
the BF16 PV GEMM. For BF16 GeGLU on the
951-row language prefix and 50-row action path, the feature computes the
tanh approximation in FP32 and writes only the gated output in BF16. The fixed 50-row action MLP
uses a 20-tile Cube gate/up projection with 64-row zN output. GeGLU
reads the 50 valid rows and writes a zN activation, clearing the 14 padding rows.
Its 16 Cube tiles consume the activation and load-time packed down weights,
accumulate in FP32, and write the 50 valid rows in BF16.
On the same device, the 951-row language down projection assigns 20
independent output regions to Cube cores in a 5 × 4 grid. Each core uses
CATLASS double buffering with the existing packed NZ weights. The prefix
gate/up weights are also packed in paired 96-column groups and a final
64-column pair. The bias-free post-attention residual RMSNorm writes its
BF16 residual in row-major order and its normalized activation directly in
zN with nine zero rows for the gate/up projection. The mixed Cube/Vector kernel writes BF16 projection tiles
of up to 160 × 192 to two
staging slots per core. GeGLU consumes the tiles and writes directly into
the down projection's zN input, clearing nine padding rows. The down
projection accumulates in FP32 and writes the
951 valid rows in BF16.
For the three-view vision input, the feature also splits the 768-row QKV
projection and adds the checkpoint biases in a single vector kernel.

Use the benchmark JSON for both accuracy and latency. The fixed reference is
the partner BF16 output for these inputs, 50 × 32 little-endian FP32 values
(SHA-256 `5d55ea9aded06d560166354da80f2f6664a85afe6bb412458b29b172d42c3452`).
A passing result has `validation.correct == true`: all actions are finite,
relative L2 error ≤ 0.05 and maximum absolute error ≤ 0.05. The benchmark can
exit successfully with `validation.correct == false`.

Both measured runs passed with relative L2 error 0.020608 and maximum
absolute error 0.019531 against the same reference.
