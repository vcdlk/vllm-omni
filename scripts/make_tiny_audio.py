"""Create a small, untrained Stable Audio checkpoint for API tests only."""
from pathlib import Path
import torch
from diffusers import AutoencoderOobleck, StableAudioDiTModel, StableAudioPipeline, CosineDPMSolverMultistepScheduler
from diffusers.pipelines.stable_audio.modeling_stable_audio import StableAudioProjectionModel
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import T5TokenizerFast, T5Config, T5EncoderModel

torch.manual_seed(42)
words = "<pad> </s> <unk> Gentle rain in a quiet forest".split()
backend = Tokenizer(models.Unigram([(w, -1.0) for w in words], unk_id=2))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = T5TokenizerFast(tokenizer_object=backend, extra_ids=0, model_max_length=32)
encoder = T5EncoderModel(T5Config(vocab_size=128, d_model=64, d_ff=128, num_layers=1, num_heads=2, d_kv=32))
pipeline = StableAudioPipeline(
    tokenizer=tokenizer, text_encoder=encoder,
    projection_model=StableAudioProjectionModel(64, 64, 0, 6),
    transformer=StableAudioDiTModel(sample_size=96, in_channels=8, out_channels=8, num_layers=1,
        attention_head_dim=64, num_attention_heads=1, num_key_value_attention_heads=1,
        cross_attention_dim=64, cross_attention_input_dim=64, global_states_input_dim=128),
    vae=AutoencoderOobleck(encoder_hidden_size=8, decoder_channels=8, decoder_input_channels=8,
        channel_multiples=[1, 2, 2, 4, 4]),
    scheduler=CosineDPMSolverMultistepScheduler(),
)
pipeline.save_pretrained(Path(__file__).resolve().parent / "tiny-stable-audio")
