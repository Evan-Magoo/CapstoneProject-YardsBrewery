from pathlib import Path
import shutil
from ultralytics import YOLO

MODEL_PATH = Path("runs/classify/train-18/weights/best.pt")  # update to your run path
VAL_DIR = Path("training_data/val")  # folder containing bad_cans/, good_cans/, no_cans/
OUT_DIR = Path("misclassified_review")  # set to None if you don't want files copied
COPY_WRONG_IMAGES = True
DEVICE = "mps"  # "mps", "cpu", or 0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
  if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")
  if not VAL_DIR.exists():
    raise FileNotFoundError(f"Validation directory not found: {VAL_DIR}")

  model = YOLO(str(MODEL_PATH))

  # Collect labeled validation images from each class subfolder
  samples = []
  for class_dir in sorted(VAL_DIR.iterdir()):
    if not class_dir.is_dir() or class_dir.name.startswith("."):
      continue
    true_label = class_dir.name
    for img_path in sorted(class_dir.iterdir()):
      if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
        samples.append((true_label, img_path))

  if not samples:
    print(f"[ERROR] No images found under {VAL_DIR}")
    return

  if COPY_WRONG_IMAGES and OUT_DIR is not None:
    if OUT_DIR.exists():
      shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

  img_paths = [str(p) for _, p in samples]
  results = model.predict(
      source=img_paths, device=DEVICE, verbose=False, stream=False
  )

  wrong = []
  for (true_label, img_path), res in zip(samples, results):
    probs = res.probs
    top1_idx = int(probs.top1)
    pred_label = res.names[top1_idx]
    top1_conf = float(probs.top1conf)

    # Build a readable probability breakdown sorted highest -> lowest
    all_probs = probs.data.detach().cpu().numpy()
    prob_pairs = sorted(
        ((res.names[i], float(all_probs[i])) for i in range(len(all_probs))),
        key=lambda x: x[1],
        reverse=True,
    )
    prob_str = ", ".join(f"{name}={score:.3f}" for name, score in prob_pairs)

    if pred_label != true_label:
      wrong.append(
          (true_label, pred_label, top1_conf, img_path, prob_str, all_probs)
      )

      if COPY_WRONG_IMAGES and OUT_DIR is not None:
        # Group by "true_as_pred" so bad_cans predicted as good_cans are easy to open together
        dest_dir = OUT_DIR / f"true_{true_label}__pred_{pred_label}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dest_dir / img_path.name)

  total = len(samples)
  correct = total - len(wrong)
  acc = (correct / total * 100.0) if total else 0.0

  print(f"Evaluated {total} images: {correct} correct, {len(wrong)} wrong ({acc:.2f}%)\n")

  # Sort worst false negatives on bad_cans first (high confidence in good_cans = biggest concern)
  wrong.sort(
      key=lambda item: (
          0 if (item[0] == "bad_cans" and item[1] == "good_cans") else 1,
          -item[2],
      )
  )

  for idx, (true_label, pred_label, conf, img_path, prob_str, _) in enumerate(
      wrong, 1
  ):
    print(
        f"[{idx:02d}] TRUE: {true_label:10s} | PRED: {pred_label:10s} "
        f"({conf:.3f}) | {img_path.name}"
    )
    print(f"      Probs: {prob_str}")
    print(f"      Path : {img_path}")


if __name__ == "__main__":
  main()