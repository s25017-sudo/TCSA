"""TCSA for the image models: Stable Diffusion v1.4, SDXL and Stable Diffusion 3."""
import torch
from PIL import Image

from . import core
from .concepts import SD3_NUDITY_PAIRS


class StableDiffusion:
    """Stable Diffusion v1.4. The other two models override what differs."""
    repo = "CompVis/stable-diffusion-v1-4"
    size, steps, guidance = 512, 50, 7.5
    score = "projection"    # layer score, see core.build_vectors
    text_dim = None         # number of prompt-embedding channels that d covers
    stream = None           # part of a tuple output to steer (SD3 only)

    def __init__(self, device="cuda"):
        self.device = device
        self.pipe = self.load()
        self.pipe.set_progress_bar_config(disable=True)
        self.d = self.steering = None

    # ---- model-specific parts

    def load(self):
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
        scheduler = DPMSolverMultistepScheduler.from_pretrained(self.repo, subfolder="scheduler")
        return StableDiffusionPipeline.from_pretrained(
            self.repo, scheduler=scheduler, torch_dtype=torch.float32,
            safety_checker=None).to(self.device)

    def sites(self):
        return core.unet_sites(self.pipe.unet)

    def tokens(self, text, tokenizer, encoder):
        ids = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids
        return encoder(ids.to(self.device))[0]

    def embed_word(self, word):
        """CLIP embedding of a word, averaged over the padded sequence."""
        emb = self.tokens(word, self.pipe.tokenizer, self.pipe.text_encoder)
        return emb.float().mean(1).squeeze(0)

    def encode(self, prompt, negative, size):
        """Returns the conditional embedding, the unconditional one and extra UNet inputs."""
        cond, uncond = (self.tokens(t, self.pipe.tokenizer, self.pipe.text_encoder)
                        for t in (prompt, negative))
        return cond, uncond, {}

    def denoiser(self):
        return self.pipe.unet

    def predict(self, latents, t, embeds, extra):
        x = self.pipe.scheduler.scale_model_input(torch.cat([latents] * 2), t)
        x = x.to(self.pipe.unet.dtype)
        return self.pipe.unet(x, t, encoder_hidden_states=embeds, **extra).sample

    def decode(self, latents):
        return self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor).sample

    # ---- offline: concept direction and steering vectors

    def prompt_pairs(self, name, concept, num_pairs):
        return concept.prompt_pairs(num_pairs)

    def set_concept(self, name, concept, vectors_path, num_pairs=None, steps=None,
                    beta=2.0, r_max=0.5, temperature=1.0, allocation=None):
        """Prepare the model to erase `concept`. The vectors are cached in `vectors_path`."""
        steps = steps or self.steps

        def run(prompt, seed, recorder):
            recorder.step = 0

            def next_step(pipe, step, timestep, kwargs):
                recorder.step += 1
                return kwargs

            generator = torch.Generator(self.device).manual_seed(seed)
            self.pipe(prompt=prompt, num_inference_steps=steps, generator=generator,
                      callback_on_step_end=next_step, output_type="latent")

        with torch.no_grad():
            self.d = core.concept_direction(self.embed_word, concept)
            data = core.cached_vectors(vectors_path, lambda: core.build_vectors(
                self.sites(), self.prompt_pairs(name, concept, num_pairs), run,
                score=self.score, stream=self.stream))
        strengths = core.layer_strengths(data["scores"], beta,
                                         allocation or concept.allocation,
                                         temperature=temperature)
        self.r_max = r_max
        self.steering = core.Steering(self.sites(), data, strengths, stream=self.stream)

    # ---- inference

    @torch.no_grad()
    def generate(self, prompt, seed=42, mode="both", schedule=None, steps=None,
                 guidance=None, size=None, negative=""):
        """mode: "none" (original model), "text", "activation" or "both" (TCSA)."""
        schedule = schedule or core.Schedule()
        size = size or self.size
        guidance = self.guidance if guidance is None else guidance
        scheduler, net = self.pipe.scheduler, self.denoiser()

        cond, uncond, extra = self.encode(prompt, negative, size)
        erased = cond
        if mode in ("text", "both"):
            k = self.text_dim or cond.shape[-1]
            erased = torch.cat([core.project_out(cond[..., :k], self.d, self.r_max),
                                cond[..., k:]], dim=-1)

        scheduler.set_timesteps(steps or self.steps, device=self.device)
        side = size // self.pipe.vae_scale_factor
        latents = torch.randn((1, net.config.in_channels, side, side), device=self.device,
                              dtype=net.dtype,
                              generator=torch.Generator(self.device).manual_seed(seed))
        latents = latents * getattr(scheduler, "init_noise_sigma", 1.0)

        for i, t in enumerate(scheduler.timesteps):
            phi = schedule(float(t) / 1000)
            if self.steering:
                self.steering.set(i, phi if mode in ("activation", "both") else 0.0)
            embeds = torch.cat([uncond, core.blend(cond, erased, phi)]).to(net.dtype)
            eps_uncond, eps_cond = self.predict(latents, t, embeds, extra).chunk(2)
            eps = eps_uncond + guidance * (eps_cond - eps_uncond)
            latents = scheduler.step(eps, t, latents).prev_sample

        image = (self.decode(latents) / 2 + 0.5).clamp(0, 1)
        image = image[0].permute(1, 2, 0).float().cpu().numpy()
        return Image.fromarray((image * 255).astype("uint8"))


class StableDiffusionXL(StableDiffusion):
    repo = "stabilityai/stable-diffusion-xl-base-1.0"
    score = "difference"
    text_dim = 768          # d comes from CLIP ViT-L, the first 768 channels

    def load(self):
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
        scheduler = DPMSolverMultistepScheduler.from_pretrained(self.repo, subfolder="scheduler")
        return StableDiffusionXLPipeline.from_pretrained(
            self.repo, scheduler=scheduler, torch_dtype=torch.float16, variant="fp16",
            use_safetensors=True).to(self.device)

    def encode(self, prompt, negative, size):
        cond, uncond, pooled, pooled_uncond = self.pipe.encode_prompt(
            prompt=prompt, negative_prompt=negative, device=self.device,
            do_classifier_free_guidance=True)
        dtype = self.pipe.unet.dtype
        time_ids = torch.tensor([[size, size, 0, 0, size, size]] * 2, dtype=dtype,
                                device=self.device)
        extra = {"text_embeds": torch.cat([pooled_uncond, pooled]).to(dtype),
                 "time_ids": time_ids}
        return cond.float(), uncond.float(), {"added_cond_kwargs": extra}

    def decode(self, latents):
        self.pipe.vae.float()       # the SDXL VAE overflows in half precision
        return super().decode(latents.float())


class StableDiffusion3(StableDiffusion):
    """SD3 has no cross-attention, so the joint-attention output is steered instead.

    The attention module returns (image tokens, text tokens); `stream` selects which of
    the two is steered.
    """
    repo = "stabilityai/stable-diffusion-3-medium-diffusers"
    size, steps, guidance = 1024, 28, 7.0

    def __init__(self, device="cuda", stream="text"):
        super().__init__(device)
        self.stream = ("image", "text").index(stream)

    def load(self):
        from diffusers import StableDiffusion3Pipeline
        return StableDiffusion3Pipeline.from_pretrained(
            self.repo, torch_dtype=torch.float16).to(self.device)

    def sites(self):
        return {"joint": [block.attn for block in self.pipe.transformer.transformer_blocks]}

    def prompt_pairs(self, name, concept, num_pairs):
        if name == "nudity":
            n = num_pairs or concept.num_pairs
            return (SD3_NUDITY_PAIRS * (n // len(SD3_NUDITY_PAIRS) + 1))[:n]
        return concept.prompt_pairs(num_pairs)

    def embed_word(self, word):
        """T5 embedding of a word, taken at token index 1."""
        return self.tokens(word, self.pipe.tokenizer_3, self.pipe.text_encoder_3)[0, 1].float()

    def encode(self, prompt, negative, size):
        cond, uncond, pooled, pooled_uncond = self.pipe.encode_prompt(
            prompt=prompt, prompt_2=prompt, prompt_3=prompt, negative_prompt=negative,
            negative_prompt_2=negative, negative_prompt_3=negative, device=self.device)
        return cond, uncond, {"pooled_projections": torch.cat([pooled_uncond, pooled])}

    def denoiser(self):
        return self.pipe.transformer

    def predict(self, latents, t, embeds, extra):
        return self.pipe.transformer(
            hidden_states=torch.cat([latents] * 2), timestep=t.expand(2),
            encoder_hidden_states=embeds, **extra).sample


MODELS = {"sd14": StableDiffusion, "sdxl": StableDiffusionXL, "sd3": StableDiffusion3}
