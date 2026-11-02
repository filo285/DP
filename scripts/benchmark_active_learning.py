"""Bounded, synthetic runtime/equivalence check; does not train or read datasets."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from dp2.baseline import Config, build_model
from dp2.mc_dropout.inference import mc_dropout_predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.manual_seed(42)
    model = build_model(Config(encoder_weights=None)).to(args.device).eval()
    images = torch.randn(1, 3, args.size, args.size, device=args.device)
    def synchronize():
        if torch.device(args.device).type == "cuda":
            torch.cuda.synchronize(args.device)
    timings, results = {}, {}
    for cached in (False, True):
        mc_dropout_predict(model, images, 2, 42, cache_features=cached)
        synchronize()
        started = time.perf_counter()
        for _ in range(args.repeats):
            result = mc_dropout_predict(model, images, args.passes, 42, cache_features=cached)
        synchronize()
        timings[str(cached)] = (time.perf_counter() - started) / args.repeats
        results[cached] = result
    for name in ("mean_probabilities", "std_probabilities", "mutual_information", "vcdr_samples"):
        torch.testing.assert_close(getattr(results[False], name), getattr(results[True], name), rtol=0, atol=0, equal_nan=True)
    report = {"device": args.device, "gpu": torch.cuda.get_device_name(args.device) if images.is_cuda else None,
              "torch": str(torch.__version__), "image_size": args.size, "passes": args.passes,
              "repeats": args.repeats, "full_seconds_per_image": timings["False"],
              "cached_seconds_per_image": timings["True"], "speedup": timings["False"] / timings["True"],
              "bitwise_equivalent": True, "scope": "Synthetic MC inference only, not end-to-end study speedup"}
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
