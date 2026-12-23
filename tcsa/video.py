"""TCSA for the text-to-video models: ZeroScope and LaVie."""
import os
import sys
from importlib.util import find_spec

import torch

from . import core

STAGES = ("mid", "up")      # the down blocks are not steered in the video models


class ZeroScope:
    repo = "cerspense/zeroscope_v2_576w"
    width, height, frames, fps = 576, 320, 16, 16
    steps, guidance = 25, 25.0
    beta, r_max = 2.0, 0.5
    schedule = core.Schedule(tau_relax=0.2, phi_min=0.5)

    def __init__(self, device="cuda", **kwargs):
        self.device = device
        self.pipe = self.load(**kwargs)
        self.pipe.set_progress_bar_config(disable=True)
        self.concepts = {}

    def load(self):
        from diffusers import TextToVideoSDPipeline
        pipe = TextToVideoSDPipeline.from_pretrained(self.repo, torch_dtype=torch.float16)
        pipe.enable_vae_slicing()
        return pipe.to(self.device)

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.half)

    def noise_shape(self):
        f = self.pipe.vae_scale_factor
        return (1, self.pipe.unet.config.in_channels, self.frames,
                self.height // f, self.width // f)

    def initial_noise(self, seed):
        torch.manual_seed(seed)
        torch.randn(self.noise_shape(), dtype=torch.half)   # the second draw is the one used
        return torch.randn(self.noise_shape(), dtype=torch.half).to(self.device)

    def scheduler_kwargs(self, seed):
        return {}

    def decode(self, latents):
        """Returns uint8 frames [frames, height, width, 3]."""
        latents = latents[0].transpose(0, 1) / self.pipe.vae.config.scaling_factor
        video = torch.cat([self.pipe.vae.decode(x).sample for x in latents.split(8)])
        video = video.clamp(-1, 1).add(1).mul(127.5).byte()
        return video.permute(0, 2, 3, 1).cpu().numpy()

    # ---- offline: concept direction and steering vectors

    def embed_word(self, word):
        tokenizer = self.pipe.tokenizer
        ids = tokenizer(word, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids
        return self.pipe.text_encoder(ids.to(self.device))[0].float().mean(1).squeeze(0)

    def encode(self, prompt, negative=None):
        """[unconditional, conditional] prompt embeddings."""
        return self.pipe._encode_prompt(
            prompt=prompt, device=self.device, num_images_per_prompt=1,
            do_classifier_free_guidance=True, negative_prompt=negative)

    @torch.no_grad()
    def set_concept(self, name, concept, vectors_path, num_pairs=10, beta=None, r_max=None,
                    allocation=None):
        """Prepare `concept` for erasure. The vectors are cached in `vectors_path`."""
        beta = self.beta if beta is None else beta
        r_max = self.r_max if r_max is None else r_max
        scheduler = self.pipe.scheduler

        def run(prompt, seed, recorder):
            # The activations are recorded at every timestep on the initial noise.
            with torch.autocast("cuda", dtype=torch.half):
                embeds = self.encode(prompt)
                noise = torch.randn(self.noise_shape(), dtype=torch.half, device=self.device,
                                    generator=torch.Generator(self.device).manual_seed(seed))
                noise = noise * scheduler.init_noise_sigma
                scheduler.set_timesteps(self.steps, device=self.device)
                for step, t in enumerate(scheduler.timesteps):
                    recorder.step = step
                    x = scheduler.scale_model_input(torch.cat([noise] * 2), t)
                    self.pipe.unet(x, t, encoder_hidden_states=embeds)

        sites = core.unet_sites(self.pipe.unet, STAGES)
        data = core.cached_vectors(vectors_path, lambda: core.build_vectors(
            sites, concept.prompt_pairs(num_pairs), run, score="difference"))
        strengths = core.layer_strengths(data["scores"], beta,
                                         allocation or concept.allocation, rule="power")
        d = core.concept_direction(self.embed_word, concept)
        self.concepts[name] = (d, r_max, data, strengths)

    # ---- inference

    @torch.no_grad()
    def generate(self, prompt, concept, seed=42, mode="both", schedule=None, negative=None):
        """mode: "none" (original model), "text", "activation" or "both" (TCSA)."""
        schedule = schedule or self.schedule
        scheduler = self.pipe.scheduler
        with self.autocast():
            uncond, cond = self.encode(prompt, negative).chunk(2)
            erased, steering = cond, None
            if mode != "none":
                d, r_max, data, strengths = self.concepts[concept]
                if mode in ("text", "both"):
                    erased = core.project_out(cond, d, r_max)
                if mode in ("activation", "both"):
                    steering = core.Steering(core.unet_sites(self.pipe.unet, STAGES), data,
                                             strengths, average_frames=True)
            scheduler.set_timesteps(self.steps, device=self.device)
            latents = self.initial_noise(seed)
            kwargs = self.scheduler_kwargs(seed)
            for i, t in enumerate(scheduler.timesteps):
                phi = schedule(float(t) / 1000)
                if steering:
                    steering.set(i, phi)
                embeds = torch.cat([uncond, core.blend(cond, erased, phi)])
                x = scheduler.scale_model_input(torch.cat([latents] * 2), t)
                eps_uncond, eps_cond = self.pipe.unet(
                    x, t, encoder_hidden_states=embeds).sample.chunk(2)
                eps = eps_uncond + self.guidance * (eps_cond - eps_uncond)
                latents = scheduler.step(eps, t, latents, **kwargs).prev_sample
            if steering:
                steering.remove()
            return self.decode(latents)


class LaVie(ZeroScope):
    """Needs a clone of https://github.com/Vchitect/LaVie with its base weights."""
    width, height, frames, fps = 512, 320, 16, 8
    steps, guidance = 50, 7.5
    beta, r_max = 1.0, 1.0
    schedule = core.Schedule(tau_relax=0.3, phi_min=0.0)

    def load(self, root="LaVie"):
        base = os.path.join(root, "base")
        sys.path[:0] = [base, os.path.join(base, "pipelines")]
        from argparse import Namespace

        from diffusers import AutoencoderKL, DDPMScheduler
        from download import find_model
        from models import get_models
        from pipeline_videogen import VideoGenPipeline
        from transformers import CLIPTextModel, CLIPTokenizer

        weights = os.path.join(root, "pretrained_models")
        sd = os.path.join(weights, "stable-diffusion-v1-4")
        half = {"torch_dtype": torch.float16}
        unet = get_models(Namespace(model="UNet"), sd).to(self.device, dtype=torch.float16)
        unet.load_state_dict(find_model(os.path.join(weights, "lavie_base.pt")))
        pipe = VideoGenPipeline(
            vae=AutoencoderKL.from_pretrained(sd, subfolder="vae", **half),
            text_encoder=CLIPTextModel.from_pretrained(sd, subfolder="text_encoder", **half),
            tokenizer=CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer"),
            scheduler=DDPMScheduler.from_pretrained(
                sd, subfolder="scheduler", beta_start=0.0001, beta_end=0.02,
                beta_schedule="linear"),
            unet=unet.eval()).to(self.device)
        if find_spec("xformers"):
            pipe.enable_xformers_memory_efficient_attention()
        return pipe

    def autocast(self):
        return torch.autocast("cuda", enabled=False)

    def initial_noise(self, seed):
        self.generator = torch.Generator(self.device).manual_seed(seed)
        return self.pipe.prepare_latents(
            1, self.pipe.unet.config.in_channels, self.frames, self.height, self.width,
            torch.float16, self.device, self.generator)

    def scheduler_kwargs(self, seed):
        return self.pipe.prepare_extra_step_kwargs(self.generator, 0.0)

    def decode(self, latents):
        return self.pipe.decode_latents(latents)[0].cpu().numpy()


MODELS = {"zeroscope": ZeroScope, "lavie": LaVie}
