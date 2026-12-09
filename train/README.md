# Training

All scripts use plain PyTorch DDP and are launched with `torchrun` from the repository root
(`pip install -e ".[train]"`). The commands below reproduce the paper's recipe; the global batch size is
GPUs x `--batch_size` x `--accumulation`.

## Data

**PointOdyssey** ([y-zheng18/point_odyssey](https://github.com/y-zheng18/point_odyssey), train split). Split the
annotations into 160-frame clips (frames are read from the original `rgbs/` folders):

```bash
python -m train.prepare_pointodyssey --root data/pointodyssey/train --out data/pointodyssey_clips
```

**Kubric**: CoTracker3's 120-frame MOVi-F videos
([facebook/CoTracker3_Kubric](https://huggingface.co/datasets/facebook/CoTracker3_Kubric)). Extract every
`<scene>.tar.gz` into `data/kubric/`, giving `data/kubric/<scene>/frames/*.png` and `data/kubric/<scene>/<scene>.npy`.

Clips are drawn with a random temporal offset and a random crop with the model's aspect ratio. Kubric's 120 frames
are extended to 141 by playing them back and forth.

## 1. Video-model tracker

Convert the pretrained video model (downloads Cosmos-Predict2.5-2B, for which you need to accept the NVIDIA Open
Model License on Hugging Face, or Wan2.1-T2V-1.3B, plus the Wan2.1 VAE):

```bash
python -m train.convert_base_weights --backbone cosmos --out weights/base_cosmos.safetensors
```

Stage 1 (256 x 448, 20k steps, LR 1e-5, global batch 64) and stage 2 (480 x 832, steps 20k-40k, LR 5e-6 with cosine
decay, global batch 128; the optimizer state carries over):

```bash
torchrun --nproc_per_node 8 -m train.train_tracker --backbone cosmos --init weights/base_cosmos.safetensors \
    --height 256 --width 448 --steps 20000 --lr 1e-5 --accumulation 8 --out runs/cosmos
torchrun --nproc_per_node 8 -m train.train_tracker --backbone cosmos --resume runs/cosmos/step-020000.pt \
    --height 480 --width 832 --steps 40000 --lr 5e-6 --schedule cosine --accumulation 16 \
    --gradient_checkpointing --out runs/cosmos
```

A step is one window update: every training group is a 141-frame clip, trained window by window (frames 0-60, 40-100,
80-140), each window receiving the model's own corrupted predictions of the overlap frames as history, followed by an
independent 61-frame clip. The 2B model trains with full fine-tuning in DDP, which needs 80 GB GPUs. The paper trained
on 64 (stage 1) and 128 (stage 2) GPUs; Wan uses the same commands with `--backbone wan`.

Export the result for inference with `python -m train.export --checkpoint runs/cosmos/step-040000.pt --out
weights/tracker_cosmos.safetensors` and load it with `vimo.hub.load_video_tracker("cosmos", path)`.

## 2. Refiner

Record the tracker's predictions on every training clip, clean and degraded (motion blur, low-light noise,
down/upsampling or H.264 compression), then train the refiner (20k steps, global batch 128):

```bash
torchrun --nproc_per_node 8 -m train.build_refiner_data --model cosmos --out data/refiner_cosmos
torchrun --nproc_per_node 8 -m train.train_refiner --data data/refiner_cosmos --batch_size 2 --accumulation 8 \
    --out runs/refiner_cosmos
```

`--weights` selects your own tracker. The paper trains one refiner per tracker, on that tracker's errors.

## 3. Distilled student

See [`student/README.md`](student/README.md).
