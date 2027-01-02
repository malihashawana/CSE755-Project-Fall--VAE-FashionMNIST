# CSE 755 Fashion-MNIST data pipeline

From the project root, run these commands in PowerShell with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m pytest tests
```

The first run downloads [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
through [torchvision](https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.FashionMNIST.html).
Later runs reuse the files in `data/FashionMNIST/raw/`. Git ignores this directory.

**Group seed 1002.** Appendix A uses the last four digits of the group's smallest
student ID as the seed. Both the command and `train_val_loaders()`
use this seed by default to recreate the split and training shuffle order on each run.

- `train_val_loaders()` returns 55,000 training and 5,000 validation examples.
  Only the training loader shuffles. Use `--batch-size` to change the default of 128.
- Each batch contains grayscale images of shape `(B, 1, 28, 28)` and integer labels
  of shape `(B,)`. The original pixel values are divided by 255 to give floats in
  `[0, 1]`. The last batch can be smaller.
- The command prints split sizes, batch shapes and the first training batch's pixel
  range. The 10,000 test examples are downloaded with the dataset and kept separate.
  Use `final_test_loader()` only for the final report numbers.

## AI assistance

Codex generated the tests and setup instructions.
Claude code reviewed the zero-KL test(T11), T12: test derivation, and suggested the revised test. 