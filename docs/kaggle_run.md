# Running the pipeline on Kaggle (one T4)

1. New notebook; Settings -> Accelerator: GPU T4; Internet: On. Add this repository's `src/` files as a dataset (or clone the repository).
2. Cell 1 (guard):
```python
import torch
assert torch.cuda.is_available(), "No GPU attached"
print(torch.__version__, torch.cuda.get_device_name(0))
```
3. Cell 2 (setup): copy `src/*.py` to `/kaggle/working`, `os.makedirs('/kaggle/working/drs_out', exist_ok=True)`.
4. Cells 3-5: `ft`, `clean`, `cert` (commands in the main README).
5. Use **Save Version -> Save & Run All (Commit)**. Files in `/kaggle/working` of an interactive session are deleted when the session restarts; only a committed version keeps its output.
