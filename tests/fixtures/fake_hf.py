"""Stand-in for the ``hf`` command: fills a Hub cache without downloading anything.

``hf download REPO [FILE ...]`` writes few-byte files where the real command puts
them, under HF_HUB_CACHE. Its output is what huggingface_hub's own ``hf`` wrote
to a log file, progress bars and terminal codes included. Without a login the
gated DINOv3 repository is refused in the real command's words. Environment
variables select what a test needs:

    FAKE_HF_LOGIN  any value: act as if ``hf auth login`` had been run
    FAKE_HF_DELAY  seconds to wait before the files appear (default 0)
    FAKE_HF_TRACE  append each call's arguments here, one JSON list per line

Like the real command, it draws no bars when AI_AGENT says an agent started it,
unless HF_HUB_DISABLE_PROGRESS_BARS is 0.
"""
import json
import os
import sys
import time
from pathlib import Path

REVISION = "a" * 40
BAR = "\n\rDownloading bytes: {done}            \x1b[A"


def main():
    command, repo, *files = sys.argv[1:]
    assert command == "download", sys.argv
    trace = os.environ.get("FAKE_HF_TRACE")
    if trace:
        with open(trace, "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\n")
    if "dinov3" in repo and not os.environ.get("FAKE_HF_LOGIN"):
        # The bars are drawn once more on the way out, after the error.
        sys.stderr.write(BAR.format(done="22.0kB") + "\n")
        print(f"\x1b[1m\x1b[31mError: Access denied. Model '{repo}' requires approval.\x1b[0m\n"
              "Hint: set HF_DEBUG=1 as environment variable for full traceback.", file=sys.stderr)
        sys.stderr.write("\rDownloading bytes: 22.0kB            \n")
        sys.exit(1)
    # The real command counts bytes in a log file only when it is told to.
    counts = os.environ.get("TQDM_POSITION") == "-1"
    hidden = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", os.environ.get("AI_AGENT", "0")) != "0"
    if not hidden:
        sys.stderr.write(BAR.format(done="10.5MB") if counts else "\rFetching files:   0%")
    sys.stderr.flush()
    time.sleep(float(os.environ.get("FAKE_HF_DELAY", "0")))
    folder = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo.replace("/", "--"))
    for name in files or ["config.json", "model.safetensors"]:
        target = folder / "snapshots" / REVISION / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"weights")
    (folder / "refs").mkdir(exist_ok=True)
    (folder / "refs" / "main").write_text(REVISION)
    print(f"\x1b[32m✓ Downloaded\x1b[0m\n  path: {folder / 'snapshots' / REVISION}")


if __name__ == "__main__":
    main()
