import argparse
import os

from tripwire_monitor import run_monitor


def parse_args():
    parser = argparse.ArgumentParser(description="Tripwire CCTV monitor")
    parser.add_argument(
        "--source",
        default="ballthrow.mp4",
        help="Video file path or RTSP URL",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_source =  "ballthrow.mp4" # args.source

    if not os.path.exists(video_source) and not str(video_source).lower().startswith("rtsp"):
        print(f"Error: source '{video_source}' was not found.")
        return

    run_monitor(video_source)


if __name__ == "__main__":
    main()

