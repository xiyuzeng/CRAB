"""Exercise CRAB detection and branch selection without model weights."""

from utils.FFT_detector import DualWindowDetector
from utils.cra_branch import branch_priority


def main():
    detector = DualWindowDetector()
    # Saved positions and precomputed utility scores for two alternatives.
    branches = [{"length": 12, "score": 0.7}, {"length": 18, "score": 0.9}]
    for step, confidence in enumerate([0.95] * 60, start=1):
        triggered, info = detector.update(confidence, step)
        if triggered:
            branch, meta = branch_priority(branches, step)
            assert branch is not None
            print(f"Step {step}: {info['pattern']}")
            print(f"Return to step {branch['length']} ({meta['rollback_distance']} steps back)")
            return
    raise AssertionError("The constant confidence sequence should trigger detection")


if __name__ == "__main__":
    main()
