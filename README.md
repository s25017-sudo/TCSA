# TCSA: Text-Conditioned Steering Attention

Code for the paper *Text-Conditioned Steering Attention for Training-Free Concept Erasure*.



## Installation

```bash
conda create -n tcsa python=3.10
conda activate tcsa
pip install -r requirements.txt
```

A CUDA GPU is required. The models are downloaded from Hugging Face on first use. For SD3, accept its licence on the model page and run `huggingface-cli login` first.


## Quick start

```bash
# one image with the concept erased
python generate_image.py --model sd14 --concept nudity --prompt "a person on the beach" --out outputs/demo

# the same image from the original model
python generate_image.py --model sd14 --mode none --prompt "a person on the beach" --out outputs/demo_original

# one video
python generate_video.py --model zeroscope --concept violence --prompt "two men in a street" --out outputs/demo_video
```

The first run for a concept generates its prompt pairs, builds the steering vectors and saves them in `vectors/`. Later runs load that file. Delete it if you change `--pairs`, `--steps` or the prompt pairs.



## Acknowledgements

This code builds on the implementations of [SAFREE](https://github.com/jaehong31/SAFREE) and [CASteer](https://github.com/Atmyre/CASteer). The steering vectors from paired prompts follow CASteer. The adversarial, artist and video evaluation settings follow SAFREE. The object and celebrity benchmarks come from [NLCE](https://github.com/alirezafarashah/NLCE). We also thank the authors of [LaVie](https://github.com/Vchitect/LaVie), [ZeroScope](https://huggingface.co/cerspense/zeroscope_v2_576w), [NudeNet](https://github.com/notAI-tech/NudeNet) and [Q16](https://github.com/ml-research/Q16).

The model can generate offensive content when erasure is switched off or fails. The word lists and prompt pairs contain explicit terms because they define what is removed.
