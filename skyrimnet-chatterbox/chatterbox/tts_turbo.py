import math
from dataclasses import dataclass
from pathlib import Path

import torch
import pyloudnorm as ln

from safetensors.torch import load_file
from transformers import AutoTokenizer

from .models.t3 import T3
from .models.s3tokenizer import S3_SR
from .models.s3gen import S3GEN_SR, S3Gen
from .models.s3gen.s3gen import drop_invalid_tokens
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond
from .models.t3.modules.t3_config import T3Config
from .models.s3gen.const import S3GEN_SIL
from .tensor_utils import (
    load_voice_encoder_safe,
    load_conditionals_safe
)
from .shared_utils import (
    check_mps_availability,
    validate_audio_file,
    load_and_preprocess_audio,
    drop_bad_tokens,
    punc_norm,
    validate_exaggeration,
    validate_text_input,
    validate_float_parameter,
    validate_audio_prompt_path,
    smart_text_splitter,
    estimate_token_count,
    concatenate_audio_tensors
)
import logging
logger = logging.getLogger(__name__)

REPO_ID = "ResembleAI/chatterbox-turbo"


@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen
    - T3 conditionals:
        - speaker_emb
        - clap_emb
        - cond_prompt_speech_tokens
        - cond_prompt_speech_emb
        - emotion_adv
    - S3Gen conditionals:
        - prompt_token
        - prompt_token_len
        - prompt_feat
        - prompt_feat_len
        - embedding
    """
    t3: T3Cond
    gen: dict

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def clone(self):
        """Create a deep copy of the Conditionals object with proper tensor cloning"""
        # Clone T3Cond - create new instance with cloned tensors
        t3_clone = T3Cond(
            speaker_emb=self.t3.speaker_emb.clone().detach() if self.t3.speaker_emb is not None else None,
            clap_emb=self.t3.clap_emb.clone().detach() if hasattr(self.t3, 'clap_emb') and self.t3.clap_emb is not None else None,
            cond_prompt_speech_tokens=self.t3.cond_prompt_speech_tokens.clone().detach() if self.t3.cond_prompt_speech_tokens is not None else None,
            cond_prompt_speech_emb=self.t3.cond_prompt_speech_emb.clone().detach() if hasattr(self.t3, 'cond_prompt_speech_emb') and self.t3.cond_prompt_speech_emb is not None else None,
            emotion_adv=self.t3.emotion_adv.clone().detach() if self.t3.emotion_adv is not None else None
        )
        
        # Clone gen dict with proper tensor handling
        gen_clone = {}
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                gen_clone[k] = v.clone().detach()
            elif isinstance(v, (list, tuple)):
                # Handle list/tuple of tensors
                gen_clone[k] = type(v)(
                    item.clone().detach() if torch.is_tensor(item) else item 
                    for item in v
                )
            else:
                # For non-tensor values, use regular copy
                gen_clone[k] = v
        
        return Conditionals(t3=t3_clone, gen=gen_clone)

    def save(self, fpath: Path):
        arg_dict = dict(
            t3=self.t3.__dict__,
            gen=self.gen
        )
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        if isinstance(map_location, str):
            map_location = torch.device(map_location)
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(T3Cond(**kwargs['t3']), kwargs['gen'])


class ChatterboxTurboTTS:
    ENC_COND_LEN = 15 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer,
        device: str,
        conds: Conditionals = None,
    ):
        self.sr = S3GEN_SR  # sample rate of synthesized audio
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds

    @classmethod
    def from_local(cls, ckpt_dir, device) -> 'ChatterboxTurboTTS':
        ckpt_dir = Path(ckpt_dir)

        # Load voice encoder
        ve = load_voice_encoder_safe(ckpt_dir, device, is_multilingual=False)

        # Turbo specific hp
        hp = T3Config(text_tokens_dict_size=50276)
        hp.llama_config_name = "GPT2_medium"
        hp.speech_tokens_dict_size = 6563
        hp.input_pos_emb = None
        hp.speech_cond_prompt_len = 375
        hp.use_perceiver_resampler = False
        hp.emotion_adv = False

        t3 = T3(hp)
        t3_state = load_file(ckpt_dir / "t3_turbo_v1.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        del t3.tfmr.wte
        t3.to(device).eval()

        # Turbo uses S3Gen with meanflow=True
        s3gen = S3Gen(meanflow=True)
        
        # Load meanflow weights
        meanflow_weights = ckpt_dir / "s3gen_meanflow.safetensors"
        if meanflow_weights.exists():
            weights = load_file(meanflow_weights)
        else:
            logger.warning("Meanflow weights not found, trying standard S3Gen weights")
            weights = load_file(ckpt_dir / "s3gen.safetensors")
        
        s3gen.load_state_dict(weights, strict=True)
        s3gen.to(device).eval()

        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if len(tokenizer) != 50276:
            print(f"WARNING: Tokenizer len {len(tokenizer)} != 50276")

        # Load conditionals if they exist
        conds = load_conditionals_safe(ckpt_dir, device, is_multilingual=False)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(cls, device) -> 'ChatterboxTurboTTS':
        # Use shared MPS checking utility
        device = check_mps_availability(device)

        # Import snapshot_download only when needed
        from huggingface_hub import snapshot_download
        
        local_path = snapshot_download(
            repo_id=REPO_ID,
            cache_dir="models",
            # Optional: Filter to download only what you need
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"]
        )

        return cls.from_local(local_path, device)

    def set_conditionals(self, conds: Conditionals):
        """
        Set the conditionals for T3 and S3Gen.
        """
        if conds is not None:
            self.conds = conds.to(self.device)

    def norm_loudness(self, wav, sr, target_lufs=-27):
        try:
            meter = ln.Meter(sr)
            loudness = meter.integrated_loudness(wav)
            gain_db = target_lufs - loudness
            gain_linear = 10.0 ** (gain_db / 20.0)
            if math.isfinite(gain_linear) and gain_linear > 0.0:
                wav = wav * gain_linear
        except Exception as e:
            print(f"Warning: Error in norm_loudness, skipping: {e}")

        return wav

    def prepare_conditionals(self, wav_fpath, exaggeration=0.5, norm_loudness=True):
        # Validate inputs
        validate_audio_file(wav_fpath)

        # IMPORTANT: Turbo doesn't support exaggeration, always use 0.0
        if exaggeration != 0.0:
            logger.warning(f"Turbo model does not support exaggeration (got {exaggeration}). Forcing to 0.0")
        exaggeration = 0.0
        
        # Use shared audio preprocessing
        s3gen_ref_wav, ref_16k_wav_tensor = load_and_preprocess_audio(wav_fpath, self.device)

        assert len(s3gen_ref_wav) / S3GEN_SR > 5.0, "Audio prompt must be longer than 5 seconds!"

        if norm_loudness:
            # Convert to numpy for loudness normalization
            s3gen_ref_wav_np = s3gen_ref_wav.cpu().numpy()
            s3gen_ref_wav_np = self.norm_loudness(s3gen_ref_wav_np, S3GEN_SR)
            s3gen_ref_wav = torch.from_numpy(s3gen_ref_wav_np).to(self.device)

        # Slice as tensor
        s3gen_ref_wav = s3gen_ref_wav[:self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(s3gen_ref_wav, S3GEN_SR, device=self.device)

        # Speech cond prompt tokens
        t3_cond_prompt_tokens = None
        plen = getattr(self.t3.hp, 'speech_cond_prompt_len', 375)
        if plen:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav_tensor[:self.ENC_COND_LEN]], max_len=plen)
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)

        # Voice-encoder speaker embedding - use tensor-native method, keep on device
        ve_embed = self.ve.embeds_from_wavs_tensor([ref_16k_wav_tensor], sample_rate=S3_SR)
        ve_embed = ve_embed.mean(dim=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1, dtype=ve_embed.dtype),
        ).to(device=self.device)
        self.conds = Conditionals(t3_cond, s3gen_ref_dict)

    def generate(
        self,
        text,
        audio_prompt_path=None,
        exaggeration=0.0,
        cfg_weight=0.0,
        temperature=0.8,
        repetition_penalty=1.2,
        min_p=0.00,
        top_p=0.95,
        top_k=1000,
        norm_loudness=True,
        # stream - left for API compatibility
        tokens_per_slice=None,
        remove_milliseconds=None,
        remove_milliseconds_start=None,
        chunk_overlap_method=None,
        language_id=None,  # Not used for turbo but kept for API compatibility
        # cache optimization params (not used by turbo but kept for API compatibility)
        max_new_tokens=750,
        max_cache_len=1050,
        t3_params={},
    ):
        # Validate inputs using shared utilities
        text = validate_text_input(text)
        temperature = validate_float_parameter(temperature, "temperature", allow_zero=False)
        top_p = validate_float_parameter(top_p, "top_p", 0.0, 1.0)
        repetition_penalty = validate_float_parameter(repetition_penalty, "repetition_penalty", allow_zero=False)

        if tokens_per_slice is not None or remove_milliseconds is not None or remove_milliseconds_start is not None or chunk_overlap_method is not None:
            print("Streaming by token slices has been discontinued due to audio clipping. Continuing with full generation.")

        # FORCE exaggeration, cfg_weight, and min_p to 0.0 for turbo (not supported)
        if cfg_weight > 0.0 or exaggeration > 0.0 or min_p > 0.0:
            logger.warning(f"Turbo does not support CFG (got {cfg_weight}), min_p (got {min_p}), or exaggeration (got {exaggeration}). Forcing all to 0.0")
        exaggeration = 0.0
        cfg_weight = 0.0
        min_p = 0.0

        if audio_prompt_path:
            validate_audio_prompt_path(audio_prompt_path)
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration, norm_loudness=norm_loudness)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        # Normalize and check if text needs chunking
        text = punc_norm(text)
        
        # Check if text needs to be chunked based on token count
        estimated_tokens = estimate_token_count(text, self.tokenizer)
        # Turbo has a higher token limit but we'll still chunk for very long texts
        max_chunk_tokens = 800  # Conservative limit for turbo
        
        if estimated_tokens <= max_chunk_tokens:
            # Text is small enough - process normally without chunking
            return self._generate_single_chunk(
                text, temperature, top_k, top_p, repetition_penalty
            )
        else:
            # Text is too large - split into chunks and process separately
            text_chunks = smart_text_splitter(text, max_chunk_tokens, self.tokenizer)
            
            # Store original conditionals for reuse
            original_conds = self.conds.clone()
            
            audio_chunks = []
            for i, chunk in enumerate(text_chunks):
                # Reset conditionals for each chunk to ensure consistency
                self.conds = original_conds.clone()
                
                chunk_audio = self._generate_single_chunk(
                    chunk, temperature, top_k, top_p, repetition_penalty
                )
                audio_chunks.append(chunk_audio)
            
            # Concatenate all audio chunks with brief silence between them
            return concatenate_audio_tensors(audio_chunks, silence_duration=0.1, sample_rate=self.sr)

    def _generate_single_chunk(
        self, 
        text, 
        temperature, 
        top_k, 
        top_p, 
        repetition_penalty
    ):
        """Generate audio for a single text chunk using turbo inference."""
        # Norm and tokenize text
        text_tokens = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        text_tokens = text_tokens.input_ids.to(self.device)

        with torch.inference_mode():
            speech_tokens = self.t3.inference_turbo(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )

            # Remove invalid and OOV tokens
            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = drop_bad_tokens(speech_tokens)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
                n_cfm_timesteps=2,
            )

            return wav
