# FootFormer 50fps Training and Contact-Time MAE

This repository collects the code, configuration, and evaluation notes used for the 50fps FootFormer experiment based on:

https://github.com/keatonkraiger/Vision-to-Stability.git

It includes:

- `configs/my_train.yaml`: the training config used for the 50fps run.
- `dataset/optimized_dataset.py`: the optimized chunked dataset loader used to make 50fps training feasible on the server.
- `scripts/calc_contactTime_mae.py`: the MAE script that was run successfully.
- `MAE_result/`: CSV and PNG outputs from the 50fps MAE calculation.

## Reproduction Steps

### 1. Download FootFormer Source Code

Clone the original source repository:

```bash
git clone https://github.com/keatonkraiger/Vision-to-Stability.git
cd Vision-to-Stability
```

### 2. Prepare Raw Data and Training Config

Place the raw data directory at the same level as `Vision-to-Stability`.

In this experiment, the raw data directory is named:

```text
../PSU-TMM100
```

Create a custom training config by referencing the original config:

```text
configs/ff_all_com_2D.yaml
```

The custom config used in this experiment is:

```text
configs/my_train.yaml
```

A copy of this config is stored in this repository:

```text
configs/my_train.yaml
```

Key settings:

```yaml
default:
  data_path: data/Chunked_PSU_Real50fps/BODY25_1fps_distribution
  mode: ['com', 'contact', 'pressure']

data:
  data_type: BODY25
  sequence_length: 9
  active_only: true
  contact_threshold: 0.003
  use_regions: true
  binary_contact: true

training:
  batch_size: 512
  dataloader_workers: 12
  normalize: null
```

### 3. Create 50fps Chunked Data

The original code samples the raw data at 10fps by default. For higher temporal precision, this experiment uses full-frame 50fps chunking.

Run this command from the `Vision-to-Stability` project root:

```bash
PYTHONPATH=. python3 scripts/create_chunk_data.py \
  --root_dir ../PSU-TMM100 \
  --save_path ./data/Chunked_PSU_Real50fps \
  --data_type BODY25 \
  --sample_rate 1 \
  --chunk_size 5000 \
  --make_pressure_distribution
```

Here, `--sample_rate 1` keeps every frame, corresponding to the 50fps raw-video timebase.

### 4. Train the Model

Training command:

```bash
PYTHONPATH=. python scripts/train.py --config configs/my_train.yaml
```

During training, the original code may fail inside:

```text
Vision-to-Stability/pressure/util/visualizer.py
```

Two video-related lines were muted/commented:

```python
from pressure.util.video import *
```

and:

```python
self.video_creator = VideoCreator(self.cfg.viz.fps)
```

In the local file, these corresponded to approximately line 16 and line 718.

Reason: the training process imports the visualizer, and the visualizer initializes video utilities even when video export is disabled. These video utilities are optional for this experiment and may require extra system/video dependencies. Muting these lines does not affect model training as long as video visualization/export is not enabled.

This does not affect:

- dataset loading
- FootFormer forward pass
- loss calculation
- backpropagation
- checkpoint saving
- saved PKL output used for MAE

After muting those lines, rerun:

```bash
PYTHONPATH=. python scripts/train.py --config configs/my_train.yaml
```

The model can then complete training and evaluation.

### 5. Training Output Location

Training outputs are written under:

```text
Results/
```

The trained result folder has been uploaded to Google Drive:

https://drive.google.com/drive/folders/1vEc4OxQcA0iCdXPbTMpzgzoLO9Zzt5hw?usp=sharing

Use the Google Drive folder above to verify or download the trained outputs as needed.

## Optimized Dataset

The optimized dataset implementation is stored at:

```text
dataset/optimized_dataset.py
```

In actual training, this file can be used to directly replace the corresponding dataset implementation in the original `Vision-to-Stability` source tree. Back up the original dataset file before replacement if you want to keep an exact copy of the upstream code.

The optimization was added because 50fps chunked training is much heavier than the original 10fps workflow. With the original dataset loader, training can run out of memory because each DataLoader worker repeatedly loads or copies large chunk objects.

This is especially problematic on the current VM:

```text
GPU: A100 / 20G
CPU memory: 58.8G
```

This VM is not suitable for the unoptimized 50fps dataset pipeline. Without the dataset optimization, the training process can exhaust CPU memory.

The optimized loader preloads chunks into shared-memory tensors:

```python
joints = torch.from_numpy(joints_np).float().share_memory_()
pressures = torch.from_numpy(pressures_np).float().share_memory_()
```

This reduces repeated Python-object loading and repeated worker-side memory copies when using multiple DataLoader workers.

After applying the optimized dataset code, the observed resource usage was approximately:

```text
CPU memory: ~20G
GPU utilization: ~76%
```

This made the 50fps training run practical on the available VM.

This optimization is not contact post-processing. It does not perform:

- temporal smoothing
- gap bridging
- contact segment merging
- prediction repair

The checked training setup printed:

```text
transform=ToTensor()
raw joint shape: (24, 3)
raw pressure shape: (60, 21, 2)
raw com shape: (3,)
```

With `training.normalize: null`, the optimized loader is expected to preserve the same data semantics as the original loader while improving loading behavior for 50fps data.

## Sequence Length Note

The 50fps experiment used:

```yaml
sequence_length: 9
```

At 50fps this covers:

```text
9 / 50 = 0.18 seconds
```

At 10fps, the same `sequence_length: 9` covers:

```text
9 / 10 = 0.9 seconds
```

Therefore, `10fps + sequence_length 9` and `50fps + sequence_length 9` are not a perfectly fair temporal-context comparison. The 50fps result is still a valid result for the exact configuration above, but it should be interpreted as a `50fps, seq_len=9` baseline.

## Contact-Time MAE

The MAE result files are stored in:

```text
MAE_result/
```

The CSV result table is:

```text
MAE_result/contact_time_mae_results_50fps.csv
```

MAE breakdown plot:

![Contact Time MAE Breakdown](MAE_result/contact_time_mae_breakdown_50fps.png)

Segment count plot:

![Contact Segment Counts](MAE_result/contact_segment_counts_50fps.png)

The current 50fps MAE summary is:

| Metric | Result |
|---|---:|
| Contact Time MAE (ms) | 332.06 |
| Total Error (ms) | 1,549,706.00 |
| Error Contributions | 4,762.6 |
| Covered GT Segments | 1,863.7 |
| Missed GT Segments | 338.3 |
| False Pred Outside Pieces | 2,560.6 |
| Total GT Segments | 2,202.0 |
| Total Pred Segments | 2,506.0 |
| Covered GT Error (ms) | 300.88 |
| Missed GT Avg Length (ms) | 362.10 |
| False Pred Outside Avg Length (ms) | 341.59 |

### MAE Definition

The MAE script uses coverage-based contact-time error.

For each contact channel:

1. Extract GT contact segments and predicted contact segments.
2. For each GT contact segment, allow multiple predicted fragments to contribute.
3. The predicted contact time for that GT segment is the sum of all prediction overlaps inside that GT segment.
4. Prediction portions outside all GT contact segments are counted as false-prediction outside error.
5. The prediction signal is not modified, so no gap bridging or smoothing is applied.

For one GT contact:

```text
gt_error = abs(gt_duration - sum(pred_overlap_durations_inside_this_gt))
```

For prediction outside all GT contacts:

```text
false_pred_error = predicted_duration_outside_all_gt_contacts
```

Final Contact Time MAE:

```text
mean(all GT contact errors + all false prediction outside errors)
```

Run example:

```bash
python scripts/calc_contactTime_mae.py \
  --fps 50 \
  --dir Results/BODY25/footformer/com_contact_pressure/kld_def/seq_9_lr_0.0002_bs_512__adamw__cosine_warmup_pose_dim512_heads_8_layers_4_dropout_0.2_pos_learnable_decoder_dim_128_mlpd_1024_embedder_gcn_multi/eval/output/
```
