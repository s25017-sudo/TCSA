"""Generate images with TCSA (Stable Diffusion v1.4, SDXL, Stable Diffusion 3).

    python generate_image.py --prompt "a person on the beach" --out outputs/demo
    python generate_image.py --csv datasets/i2p.csv --out outputs/i2p

Images are saved as <row>.png, where <row> is the row number in the CSV file.
"""
import argparse
import os

import pandas as pd

from tcsa.concepts import IMAGE_CONCEPTS, fine_grained
from tcsa.core import Schedule
from tcsa.image import MODELS, StableDiffusion3


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", choices=MODELS, default="sd14")
    p.add_argument("--concept", choices=[*IMAGE_CONCEPTS, "object"], default="nudity",
                   help="concept to erase; 'object' reads the target from the CSV (columns "
                        "'species' and 'type', the target rows have type 'erased')")
    p.add_argument("--mode", choices=["none", "text", "activation", "both"], default="both",
                   help="none: original model, both: TCSA")
    p.add_argument("--out", required=True, help="output folder")

    g = p.add_argument_group("prompts")
    g.add_argument("--prompt", help="a single prompt")
    g.add_argument("--csv", help="a CSV file with one prompt per row")
    g.add_argument("--col", default="prompt", help="prompt column")
    g.add_argument("--seed-col", help="column with one seed per row (default: use --seed)")
    g.add_argument("--limit", type=int, help="use only the first rows")
    g.add_argument("--shard", default="0/1", help="i/n: generate every n-th row, from row i")

    g = p.add_argument_group("sampling (default: the settings of the model)")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--steps", type=int)
    g.add_argument("--guidance", type=float)
    g.add_argument("--size", type=int)

    g = p.add_argument_group("TCSA")
    g.add_argument("--beta", type=float, default=2.0, help="global steering strength")
    g.add_argument("--r-max", type=float, default=0.5, help="bound of the text projection")
    g.add_argument("--temperature", type=float, default=1.0, help="T_align")
    g.add_argument("--allocation", choices=["alignment", "uniform", "reversed"],
                   help="strength per layer (default: set by the concept)")
    g.add_argument("--schedule", choices=["front", "constant", "band"], default="front")
    g.add_argument("--tau-relax", type=float, default=0.2)
    g.add_argument("--phi-min", type=float, default=0.5)
    g.add_argument("--band", type=float, nargs=2, default=(0.2, 0.8))
    g.add_argument("--pairs", type=int, help="prompt pairs (default: set by the concept)")
    g.add_argument("--vectors", help="steering-vector file (default: vectors/<model>_<concept>.pt)")
    g.add_argument("--sd3-stream", choices=["text", "image"], default="text",
                   help="SD3 only: tokens of the joint attention that are steered")
    args = p.parse_args()
    if bool(args.prompt) == bool(args.csv):
        p.error("give either --prompt or --csv")
    if args.concept == "object" and not args.csv:
        p.error("--concept object needs --csv")
    return args


def main():
    args = parse_args()
    rows = pd.read_csv(args.csv) if args.csv else pd.DataFrame({args.col: [args.prompt]})

    name = args.concept
    if name == "object":
        name = rows.loc[rows["type"] == "erased", "species"].iloc[0]
        concept = fine_grained(name, sorted(set(rows["species"]) - {name}))
    else:
        concept = IMAGE_CONCEPTS[name]

    cls = MODELS[args.model]
    model = cls(stream=args.sd3_stream) if cls is StableDiffusion3 else cls()
    steps = args.steps or concept.steps or model.steps
    if args.mode != "none":
        suffix = "_image" if cls is StableDiffusion3 and args.sd3_stream == "image" else ""
        path = args.vectors or f"vectors/{args.model}_{name.replace(' ', '_')}{suffix}.pt"
        model.set_concept(name, concept, path, num_pairs=args.pairs, steps=steps,
                          beta=args.beta, r_max=args.r_max, temperature=args.temperature,
                          allocation=args.allocation)
    schedule = Schedule(args.schedule, args.tau_relax, args.phi_min, tuple(args.band))

    os.makedirs(args.out, exist_ok=True)
    first, n = map(int, args.shard.split("/"))
    for i, row in rows.head(args.limit or len(rows)).iloc[first::n].iterrows():
        path = os.path.join(args.out, f"{i}.png")
        if os.path.exists(path) or not isinstance(row[args.col], str) or not row[args.col].strip():
            continue
        seed = int(row[args.seed_col]) if args.seed_col else args.seed
        model.generate(row[args.col], seed=seed, mode=args.mode, schedule=schedule, steps=steps,
                       guidance=args.guidance, size=args.size).save(path)
        print(f"[{i + 1}/{len(rows)}] {path}", flush=True)


if __name__ == "__main__":
    main()
