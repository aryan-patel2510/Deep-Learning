# Part A: image-only model, explained

These notes explain what was added to `partA.ipynb` to complete the image-only part of Part A. They also cover the small change made to the shared training code so that text, image and (later) fusion models all use the same loop. Every code snippet below is copied from the notebook.

---

## 1. Where the image-only model fits

Part A compares four models on the same rows of the same splits:

| Model | Input | Encoder | Head |
|---|---|---|---|
| Majority baseline | nothing | - | always predicts `informative` |
| Text-only | tweet text | TextCNN (trained) | dropout + linear |
| **Image-only** | tweet image | **ResNet18 (frozen, ImageNet weights)** | dropout + linear |
| Fusion (next step) | text + image | TextCNN + ResNet18 | dropout + linear on the concatenation |

The image-only pipeline for one row of the TSV:

```
row["image"]  ->  load + preprocess  ->  frozen ResNet18  ->  512 numbers  ->  dropout + Linear(512, 2)  ->  2 logits
"data_image/...jpg"   [3, 224, 224]         (no training)       (cached)          (the only trained part)
```

---

## 2. The shared training code was generalised (new cell "Shared training and evaluation utilities")

Before, the training loop assumed that every batch was `(token_ids, labels)`. The image model's batches are `(image_features, labels)`, and the fusion model's will be `(token_ids, image_features, labels)`. Instead of copying the loop three times, the loop now accepts **any number of input tensors, with the labels always last**.

### 2.1 `make_loaders` takes the data as an argument

```python
def make_loaders(seed, data, batch_size=64):
    """data = {"train": (inputs..., y), "val": (...), "test": (...)}.
```
```python
    train_loader = DataLoader(TensorDataset(*data["train"]),
                              batch_size=batch_size, shuffle=True, generator=g)
```

`TensorDataset(*data["train"])` unpacks the tuple. For text it is `TensorDataset(X_train, y_train)`, and for image-only it is `TensorDataset(F_train, y_train)`. Each model therefore only has to build its own `data` dictionary:

```python
TEXT_DATA = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}
```
```python
IMAGE_DATA = {"train": (F_train, y_train), "val": (F_val, y_val), "test": (F_test, y_test)}
```

### 2.2 The loops unpack "everything except the last item" as inputs

```python
        for *inputs, labels in train_loader:
            inputs = [x.to(DEVICE) for x in inputs]
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(*inputs), labels)
```

`*inputs, labels = batch` is Python's starred assignment: `labels` gets the last tensor and `inputs` gets a list of the rest. `model(*inputs)` then calls `model(ids)`, `model(image_feats)` or, later, `model(ids, image_feats)`. `predict()` uses the same pattern.

`train_one_run` gained a `data` argument. Its early-stopping, logging and checkpoint logic is unchanged. The text model trains exactly as before: the smoke test reproduced the same per-epoch training losses as before the change.

### 2.3 Two helpers replace the copy-pasted seed loop

`run_seeds(build_model, run_name, data)` trains (or loads from checkpoint) one model per seed in `SEEDS = [0, 1, 2]`. It then evaluates each model **once** on the test set and prints a per-seed table plus mean and std:

```python
        model, info = train_one_run(seed, build_model, run_name, data, **train_kwargs)
        _, _, test_loader = make_loaders(seed, data)
        logits, labels = predict(model, test_loader)
        test_metrics = evaluate(labels.numpy(), logits.argmax(dim=1).numpy(), show=False)
```

`report_best_run(runs, title, prefix)` picks the seed with the best **dev** macro-F1, so the test set is never used for choosing. It draws that seed's confusion matrix with the existing `evaluate()` function and saves its per-tweet predictions into `df_test`:

```python
    best = max(runs, key=lambda r: r["info"]["validation_macro_f1"])
```
```python
    df_test[f"{prefix}_pred"] = [ID2LABEL[int(p)] for p in preds]
    df_test[f"{prefix}_p_informative"] = torch.softmax(best["test_logits"], dim=1)[:, LABEL2ID["informative"]].numpy()
```

Those columns (`text_pred`, `image_pred`, and later `fusion_pred`) are what you'll use to find the six examples where fusion helps or fails.

The text section now uses these helpers as well:

```python
text_runs, text_results = run_seeds(
    build_model=lambda: TextOnlyClassifier(TextCNNEncoder(len(vocab))),
    run_name="text_cnn", data=TEXT_DATA)
```

`build_model` is a *function* (a `lambda`) rather than a model, because every seed must start from a fresh, untrained model created *after* `torch.manual_seed(seed)` is called.

---

## 3. Loading the frozen ResNet18

```python
@lru_cache(maxsize=1)                           # build it once, reuse for every split
def build_resnet18_backbone():
    backbone = torchvision.models.resnet18(weights=None)
    backbone.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu"))
    backbone.fc = nn.Identity()                 # drop the 1000-class ImageNet layer -> 512-d features
    backbone.requires_grad_(False)              # frozen: no gradients, nothing in it is trained
    return backbone.eval().to(DEVICE)           # eval(): BatchNorm keeps its ImageNet statistics
```

Line by line:

- `resnet18(weights=None)` builds the architecture with random weights, and `load_state_dict(...)` then fills in the ImageNet weights from the local file `datasets/pretrained/resnet18-f37072fd.pth`. Using the local file means nothing is downloaded at run time.
- `backbone.fc = nn.Identity()`: ResNet18 ends with global average pooling, which produces a 512-d vector, followed by `fc`, a `Linear(512, 1000)` for the 1000 ImageNet classes. Those classes are irrelevant here, so `fc` is replaced by `Identity` (which returns its input unchanged). The network now outputs the 512-d pooled feature vector.
- `requires_grad_(False)`: the backbone is **frozen**. None of its 11,176,512 parameters are updated, and PyTorch doesn't track gradients through it.
- `.eval()`: this matters even though nothing is trained. In `train()` mode, BatchNorm layers use the current batch's statistics and update their running averages. In `eval()` mode they use the stored ImageNet statistics, so the same image always gives the same features.
- `@lru_cache(maxsize=1)` makes repeated calls return the same backbone object instead of reloading it for each split.

---

## 4. Preprocessing the images

```python
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),                     # shorter side -> 256 px, aspect ratio kept
    transforms.CenterCrop(224),                 # 224 x 224 centre crop
    transforms.ToTensor(),                      # [3, 224, 224], values in [0, 1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

This is the standard ImageNet *evaluation* transform, the same preprocessing ResNet18 saw during its own training. `Normalize` uses the ImageNet per-channel mean and std. Skipping it would feed the network inputs on a different scale from the one it learned, and the features would be worse.

```python
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return IMAGE_TRANSFORM(im.convert("RGB"))   # handles greyscale / PNG alpha / CMYK
```

Some tweet images are greyscale, PNG with transparency or CMYK. `convert("RGB")` turns all of them into 3-channel images, which is what ResNet18 expects. The smoke test used all four kinds.

Image paths in the TSV are relative to `datasets/CrisisMMD_v2.0/`, so the dataset joins them to `IMAGE_ROOT`. It checks up front that every file exists:

```python
        assert not missing, (f"{len(missing)} of {len(self.paths)} images not found, e.g. {missing[0]}. "
                             "Download them with datasets/download_crisismmd.py")
```

---

## 5. Feature caching: why and how

Because the backbone is frozen, **the 512-d vector for a given image never changes**. Re-running ResNet18 on every image in every epoch for every seed would waste time. `extract_image_features` therefore runs the backbone once per split and saves the result:

```python
    for b, images in enumerate(loader, 1):
        feats.append(backbone(images.to(DEVICE)).float().cpu())
```
```python
    features = torch.cat(feats)                 # [N, 512]
    seconds = perf_counter() - start
    torch.save({"image_ids": image_ids, "features": features, "seconds": seconds}, cache)
```

The cache file is `checkpoints/part_a/resnet18_feats_{train,dev,test}.pt`. On later runs it is loaded instead of recomputed, but only if it was built from the same rows in the same order:

```python
        if saved["image_ids"] == image_ids:     # same rows, same order -> safe to reuse
```

This matters because row `i` of `F_train` must belong to the same tweet as row `i` of `X_train` and `y_train`. The fusion model will rely on that alignment too.

**Trade-off to mention in the report:** caching means no random data augmentation (random crops, flips), because each image is always processed the same way. With a frozen backbone and a linear head that's a reasonable choice, but it's a limitation.

---

## 6. The image-only classifier

```python
class ImageOnlyClassifier(nn.Module):
    """Dropout + linear layer on the frozen 512-d ResNet18 features.
    Same head (dropout, init) as TextOnlyClassifier, so text vs image differ only in the encoder."""
    def __init__(self, in_dim=512, n_classes=2, dropout=0.5):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_dim, n_classes)
        nn.init.normal_(self.classifier.weight, std=0.005)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, image_feats):             # image_feats: [B, 512]
        return self.classifier(self.dropout(image_feats))
```

This is the only part that is trained. It has `512 × 2 weights + 2 biases = 1,026` parameters. It deliberately copies the text model's head: dropout 0.5, a linear layer, and the same small normal initialisation. The text vs image comparison is then about the **encoder** (TextCNN on words vs ResNet18 on pixels), not about different classifier designs.

It is trained with the same code and settings as the text model:

```python
image_runs, image_results = run_seeds(
    build_model=lambda: ImageOnlyClassifier(),
    run_name="image_only", data=IMAGE_DATA)
```

That means seeds 0/1/2, Adam with lr 1e-3, batch size 64, at most 20 epochs, and early stopping with patience 3 on dev macro-F1.

---

## 7. Where each required number comes from

| Required | Where to find it |
|---|---|
| Macro-F1, accuracy, informative precision/recall | `image_results` (per seed) and the mean ± std table printed by `run_seeds`; also the `comparison` table |
| Confusion matrix | `report_best_run(image_runs, "Image-only ResNet18", prefix="image")` (best-dev seed) |
| Trainable parameters | `image_results["trainable_params"]` = 1,026 |
| Frozen (non-trained) parameters | `RESNET_FROZEN_PARAMS` = 11,176,512 (`frozen_params` column) |
| Training time | `train_seconds_per_seed` (head training, incl. per-epoch validation) **plus** `feature_extraction_seconds` (one-off ResNet18 pass) |
| Per-tweet predictions for the fusion examples | `df_test["image_pred"]`, `df_test["image_p_informative"]` |

All metrics come from the existing `evaluate()` function. Precision and recall are for the **informative** class (`pos_label="informative"`), as the brief asks.

Report both timings for the image model. Training the head takes seconds because it is one linear layer on cached vectors. The expensive part is the one-off ResNet18 pass over about 12.7k images, and reporting only the head time would undersell the true cost.

The final cell builds the comparison table, and fusion and BiLSTM rows can be added to it later:

```python
    summary_row("image-only ResNet18 (frozen) + linear", image_results,
                frozen_params=RESNET_FROZEN_PARAMS, feature_seconds=sum(FEATURE_SECONDS.values())),
```

---

## 8. Running it on the GPU

1. Make sure the images (`datasets/CrisisMMD_v2.0/data_image/`) and weights (`datasets/pretrained/resnet18-f37072fd.pth`) are on the GPU machine. If they aren't, run `datasets/download_crisismmd.py`.
2. On Linux or Colab, set `NUM_WORKERS = 4` in the image cell so JPEG decoding runs in parallel. On Windows, leave it at 0.
3. Run all cells. What you should see:
   - `Using device: cuda`
   - feature extraction progress, e.g. `[resnet18 train] batch 20/151 | 14.2s`, then `saved (9601, 512) to checkpoints/part_a/resnet18_feats_train.pt`
   - one line per epoch, e.g. `[image_only seed 0] epoch  3/20 | train loss … | val macro-F1 … | 0.1s  *best`
   - `early stopping: …` and `done: …` lines, then the tables and confusion matrix

Checkpoint files in `checkpoints/part_a/` (git-ignored):

| File | Written | Used for |
|---|---|---|
| `resnet18_feats_{split}.pt` | once per split | skip the ResNet18 pass next time |
| `image_only_seed{k}_last.pt` | every epoch | resume an interrupted run from its last epoch |
| `image_only_seed{k}_best.pt` | when a seed finishes | re-running the notebook loads it instead of retraining |

**Delete the relevant checkpoint files** (or pass `resume=False` to `run_seeds`) if you change the model, hyperparameters, tokeniser or preprocessing. Otherwise the notebook will quietly load the old results. Feature caches only need deleting if you change `IMAGE_TRANSFORM` or the backbone.

---

## 9. Points worth making in the write-up

- The image branch is a **frozen** ImageNet ResNet18 with a linear head. Only 1,026 parameters are trained, compared with 984,710 for TextCNN on the full training vocabulary (6,486 words), whose embeddings and convolutions are all learned. ImageNet features are generic (objects, scenes), not crisis-specific, so it's worth discussing whether they separate "informative" from "not informative" as well as words do.
- No augmentation is used, because features are cached. That is a deliberate efficiency trade-off.
- Both unimodal models use the same rows, labels, seeds, head and early-stopping rule, so differences come from the modality and encoder.
- The `text_pred` and `image_pred` columns in `df_test` show where the two modalities disagree. Those are the natural places to look for cases where fusion helps (one modality right, fusion right) or fails (fusion wrong when one modality was right).
- For the BiLSTM swap later, this image branch and the fusion classifier stay fixed. Only the text encoder changes.
