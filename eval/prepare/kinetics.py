"""Name the clips of the TAP-Vid Kinetics pickles: writes <pickles>/index.json for benchmarks.kinetics.

TAP-Vid Kinetics ships annotations only (https://storage.googleapis.com/dm-tapnet/tapvid_kinetics.zip). The frames
come from the Kinetics-700-2020 validation videos (e.g. the CVDF mirror, github.com/cvdfoundation/kinetics-dataset,
k700_2020_val_path.txt), converted with tapnet's unmodified converter (we used tapnet commit 730cda1, ffmpeg 7.0.2):

    python tapnet/tapvid/generate_tapvid.py --input_csv_path tapvid_kinetics.csv --output_base_path <pickles> \
        --video_root_path <videos>

The converter skips videos that are not downloaded (3 of the 1,147 are no longer available: BBSK3Wv0jXM_000112_000122,
G4Z1Ug34B5I_000224_000234, pk1yi_HMsAI_000053_000063) and stores no clip names. This script replays its order (CSV
order of the clips present in <videos>, ceil(n / 10) clips per shard) and checks it against the pickles:

    python -m eval.prepare.kinetics --csv tapvid_kinetics.csv --videos <videos> --pickles <data_root>/tapvid_kinetics
"""

import argparse
import csv
import json
import math
from pathlib import Path

from ..benchmarks import load_pickle


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True, help="tapvid_kinetics.csv")
    parser.add_argument("--videos", type=Path, required=True, help="the --video_root_path given to generate_tapvid.py")
    parser.add_argument("--pickles", type=Path, required=True, help="its --output_base_path")
    parser.add_argument("--shards", type=int, default=10)
    args = parser.parse_args()
    downloaded = {path.stem for path in args.videos.rglob("*.mp4")}
    tracks: dict[str, int] = {}
    with args.csv.open() as handle:
        for row in csv.reader(handle):
            name = f"{row[0]}_{int(row[1]):06}_{int(row[2]):06}"
            tracks[name] = tracks.get(name, 0) + 1
    names = [name for name in tracks if name in downloaded]
    per_shard = math.ceil(len(names) / args.shards)
    index = []
    for shard in range(math.ceil(len(names) / per_shard)):
        filename = f"{shard:04}_of_{args.shards:04}.pkl"
        data = load_pickle(args.pickles / filename)
        members = names[shard * per_shard : (shard + 1) * per_shard]
        assert len(data) == len(members), filename
        for position, (name, clip) in enumerate(zip(members, data, strict=True)):
            assert len(clip["points"]) == tracks[name], (filename, position, name)
            index.append(
                dict(clip=name, shard=filename, shard_index=position, frames=len(clip["video"]), tracks=tracks[name])
            )
    (args.pickles / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"{len(index)} clips; missing videos: {sorted(set(tracks) - downloaded)}")


if __name__ == "__main__":
    main()
