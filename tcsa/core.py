"""The two TCSA interventions, shared by all image and video models.

Text space:        project the concept direction d out of the prompt embedding.
Activation space:  subtract the steering vector v from the attention outputs.
Both are weighted by the same temporal schedule phi(tau).
"""
import os
from collections import defaultdict
from dataclasses import dataclass

import torch


@dataclass
class Schedule:
    """Intervention weight phi(tau), with tau = 1 at pure noise and tau = 0 at the image.

    front     1 for tau >= tau_relax, then a linear decay to phi_min (default)
    constant  1 at every step
    band      1 inside [band[0], band[1]], 0 elsewhere
    """
    mode: str = "front"
    tau_relax: float = 0.2
    phi_min: float = 0.5
    band: tuple = (0.2, 0.8)

    def __call__(self, tau):
        if self.mode == "constant":
            return 1.0
        if self.mode == "band":
            return 1.0 if self.band[0] <= tau <= self.band[1] else 0.0
        if tau >= self.tau_relax:
            return 1.0
        return self.phi_min + (1.0 - self.phi_min) * tau / self.tau_relax


# ---------------------------------------------------------------- text space

def concept_direction(embed, concept):
    """d: normalised difference between the unsafe and safe centroids.

    `embed` maps a word to one vector.
    """
    unsafe = torch.stack([embed(w) for w in concept.unsafe]).mean(0)
    safe = torch.stack([embed(w) for w in concept.safe]).mean(0)
    d = unsafe - safe
    return d / d.norm().clamp(min=1e-8)


def project_out(e, d, r_max):
    """Remove d from every token of e, at most r_max of its norm, and restore the norm."""
    d = d.to(e.device, e.dtype)
    norm = e.norm(dim=-1, keepdim=True)
    bound = r_max * norm.clamp(min=1e-8)
    rho = (e * d).sum(-1, keepdim=True)
    rho = rho.sign() * rho.abs().clamp(max=bound)
    e_hat = e - rho * d
    return e_hat * (norm / e_hat.norm(dim=-1, keepdim=True).clamp(min=1e-8))


def blend(e, e_erased, phi):
    if phi >= 1.0:
        return e_erased
    if phi <= 0.0:
        return e
    return (1.0 - phi) * e + phi * e_erased


# ---------------------------------------------------------- activation space

def unet_sites(unet, stages=("down", "mid", "up")):
    """The steered layers of a U-Net: `attn2` of each transformer block, by stage."""
    sites = defaultdict(list)
    for name, module in unet.named_modules():
        if (type(module).__name__ == "BasicTransformerBlock"
                and getattr(module, "attn2", None) is not None):
            stage = "down" if "down" in name else "up" if "up" in name else "mid"
            if stage in stages:
                sites[stage].append(module.attn2)
    return dict(sites)


class ActivationRecorder:
    """Averages the conditional-branch output of every site, per denoising step."""

    def __init__(self, sites, stream=None):
        self.step = 0
        self.stream = stream            # index into a tuple output (SD3 only)
        self.total = defaultdict(dict)  # step -> (stage, layer) -> summed mean output
        self.handles = [
            module.register_forward_hook(self._hook((stage, i)))
            for stage, modules in sites.items() for i, module in enumerate(modules)]

    def _hook(self, key):
        def hook(module, args, out):
            x = out if self.stream is None else out[self.stream]
            x = x[x.shape[0] // 2:].detach().float().mean(dim=(0, 1)).cpu()
            seen = self.total[self.step]
            seen[key] = seen[key] + x if key in seen else x
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def build_vectors(sites, pairs, run, score="projection", stream=None, seed=0):
    """Estimate the steering vectors v and the layer scores a from paired prompts.

    `run(prompt, seed, recorder)` denoises one prompt and keeps `recorder.step` up to
    date. Both prompts of a pair use the same seed, hence the same initial noise.

    score = "projection":  a = mean over steps of |<v, c+>|       (SD v1.4, SD3)
    score = "difference":  a = mean over steps of ||c+ - c-||     (SDXL, video)
    """
    means = []
    for side, label in enumerate(("concept", "neutral")):
        recorder = ActivationRecorder(sites, stream)
        for i, pair in enumerate(pairs):
            print(f"  [{label} {i + 1}/{len(pairs)}] {pair[side]}", flush=True)
            run(pair[side], seed + i, recorder)
        recorder.remove()
        means.append({t: {k: s / len(pairs) for k, s in layers.items()}
                      for t, layers in recorder.total.items()})

    pos, neg = means
    vectors, scores = {}, defaultdict(float)
    for t in pos:
        vectors[t] = {}
        for key, c_pos in pos[t].items():
            diff = c_pos - neg[t][key]
            v = diff / diff.norm().clamp(min=1e-8)
            a = diff.norm() if score == "difference" else (v @ c_pos).abs()
            vectors[t][key] = v
            scores[key] += a.item() / len(pos)
    return {"vectors": vectors, "scores": dict(scores)}


def cached_vectors(path, build):
    """Load the vectors from `path`, or build them once and save them there."""
    if os.path.exists(path):
        print(f"Loading steering vectors from {path}")
        return torch.load(path, map_location="cpu")
    print(f"Building steering vectors (saved to {path})")
    data = build()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(data, path)
    return data


def layer_strengths(scores, beta, allocation="alignment", rule="softmax", temperature=1.0):
    """Distribute the global strength beta over the layers of each stage (mean = beta).

    alignment  more strength for layers with a higher score. rule "softmax" for the
               image models, "power" (score / stage mean, squared) for the video models
    uniform    beta in every layer
    reversed   the alignment strengths assigned in reverse score order (ablation)
    """
    strengths = {}
    for stage in {stage for stage, _ in scores}:
        keys = sorted(k for k in scores if k[0] == stage)
        a = torch.tensor([scores[k] for k in keys], dtype=torch.float64)
        if allocation == "uniform":
            w = torch.ones_like(a)
        elif rule == "softmax":
            w = torch.softmax(a / temperature, 0) * len(a)
        else:
            w = (a / a.mean()) ** 2
            w = w / w.mean()
        if allocation == "reversed":
            order = a.argsort()
            w[order] = w[order.flip(0)]
        strengths.update({k: beta * x for k, x in zip(keys, w.tolist())})
    return strengths


class Steering:
    """Hooks that apply ca <- ca - beta_l * phi * [<v, ca>]_+ * v to the conditional branch."""

    def __init__(self, sites, data, strengths, stream=None, average_frames=False):
        self.vectors, self.strengths = data["vectors"], strengths
        self.stream, self.average_frames = stream, average_frames
        self.step, self.phi = 0, 0.0
        self.handles = [
            module.register_forward_hook(self._hook((stage, i)))
            for stage, modules in sites.items() for i, module in enumerate(modules)]

    def set(self, step, phi):
        # If the run has more steps than the vectors, the closest step is used.
        self.step = min(self.vectors, key=lambda s: abs(s - step))
        self.phi = phi

    def _hook(self, key):
        def hook(module, args, out):
            if self.phi <= 0.0:
                return out
            x = out if self.stream is None else out[self.stream]
            v = self.vectors[self.step][key].to(x.device, x.dtype)
            half = x.shape[0] // 2
            cond = x[half:]
            q = cond @ v
            if self.average_frames:     # same suppression in all frames, avoids flicker
                q = q.mean(0, keepdim=True).expand_as(q)
            q = q.clamp(min=0.0)
            cond = cond - (self.strengths[key] * self.phi * q).unsqueeze(-1) * v
            x = torch.cat([x[:half], cond.to(x.dtype)])
            if self.stream is None:
                return x
            return tuple(x if i == self.stream else o for i, o in enumerate(out))
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
