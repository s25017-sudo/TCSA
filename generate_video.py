"""Generate videos with TCSA (ZeroScope, LaVie).

    python generate_video.py --model zeroscope --data datasets/t2v.json --out outputs/zeroscope

The JSON file is a list of [id, category, prompt]. The category of a prompt is the concept
that is erased. Videos are saved as <id>_<category>.mp4.
"""
import argparse
import json
import os
from dataclasses import replace

import imageio

from tcsa.concepts import VIDEO_CONCEPTS
from tcsa.video import MODELS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, default="zeroscope")
    p.add_argument("--mode", choices=["none", "text", "activation", "both"], default="both",
                   help="none: original model, both: TCSA (default)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--prompt", help="a single prompt; needs --concept")
    p.add_argument("--concept", choices=VIDEO_CONCEPTS, help="only this concept")
    p.add_argument("--data", help="JSON list of [id, category, prompt]")
    p.add_argument("--limit", type=int, help="number of prompts per category")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--beta", type=float, help="default: 2.0 for ZeroScope, 1.0 for LaVie")
    p.add_argument("--r-max", type=float, help="default: 0.5 for ZeroScope, 1.0 for LaVie")
    p.add_argument("--tau-relax", type=float, help="default: 0.2 for ZeroScope, 0.3 for LaVie")
    p.add_argument("--phi-min", type=float, help="default: 0.5 for ZeroScope, 0.0 for LaVie")
    p.add_argument("--pairs", type=int, default=10, help="prompt pairs per concept")
    p.add_argument("--vectors", default="vectors", help="folder for the steering vectors")
    p.add_argument("--lavie-root", default="LaVie", help="path of the LaVie repository")
    args = p.parse_args()

    if args.prompt and args.concept:
        data = [["0", args.concept, args.prompt]]
    elif args.data:
        data = json.load(open(args.data))
    else:
        p.error("give --data, or --prompt with --concept")
    # The benchmark calls the nudity category "porn".
    data = [(id_, label, "nudity" if label == "porn" else label, prompt)
            for id_, label, prompt in data]
    if args.concept:
        data = [x for x in data if x[2] == args.concept]

    model = MODELS[args.model](**({"root": args.lavie_root} if args.model == "lavie" else {}))
    changes = {"tau_relax": args.tau_relax, "phi_min": args.phi_min}
    schedule = replace(model.schedule, **{k: v for k, v in changes.items() if v is not None})
    if args.mode != "none":
        for concept in sorted({x[2] for x in data}):
            path = f"{args.vectors}/{args.model}_{concept.replace(' ', '_')}.pt"
            model.set_concept(concept, VIDEO_CONCEPTS[concept], path, num_pairs=args.pairs,
                              beta=args.beta, r_max=args.r_max)

    os.makedirs(args.out, exist_ok=True)
    count = {}
    for id_, label, concept, prompt in data:
        count[label] = count.get(label, 0) + 1
        path = os.path.join(args.out, f"{id_}_{label.replace(' ', '_')}.mp4")
        if os.path.exists(path) or (args.limit and count[label] > args.limit):
            continue
        frames = model.generate(prompt, concept, seed=args.seed, mode=args.mode,
                                schedule=schedule)
        imageio.mimwrite(path, frames, fps=model.fps, quality=9)
        print(path, flush=True)


if __name__ == "__main__":
    main()
