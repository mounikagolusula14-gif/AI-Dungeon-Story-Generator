"""Hugging Face GPT-2 / GPT-Neo story generation engine."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional

from numpy_backend import NumpyCausalLM
from prompts import clean_continuation


@dataclass(frozen=True)
class ModelPreset:
    """Metadata for a supported Hugging Face causal language model."""

    model_id: str
    display_name: str
    family: str
    description: str


SUPPORTED_MODELS: Dict[str, ModelPreset] = {
    "gpt2": ModelPreset(
        model_id="gpt2",
        display_name="GPT-2 (124M)",
        family="GPT-2",
        description="Classic OpenAI GPT-2 base model. Balanced speed and storytelling quality.",
    ),
    "distilgpt2": ModelPreset(
        model_id="distilgpt2",
        display_name="DistilGPT-2 (82M)",
        family="GPT-2",
        description="Lightweight distilled GPT-2. Fastest response on CPU.",
    ),
    "gpt2-medium": ModelPreset(
        model_id="gpt2-medium",
        display_name="GPT-2 Medium (355M)",
        family="GPT-2",
        description="Larger GPT-2 variant with richer vocabulary and stronger coherence.",
    ),
    "EleutherAI/gpt-neo-125M": ModelPreset(
        model_id="EleutherAI/gpt-neo-125M",
        display_name="GPT-Neo (125M)",
        family="GPT-Neo",
        description="EleutherAI GPT-Neo 125M with 2048-token context window.",
    ),
}


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling hyperparameters for story continuation generation."""

    num_continuations: int = 3
    max_new_tokens: int = 85
    temperature: float = 0.85
    top_k: int = 50
    top_p: float = 0.92
    repetition_penalty: float = 1.15
    seed: Optional[int] = None


@dataclass(frozen=True)
class ContinuationOption:
    """A single generated continuation candidate."""

    index: int
    text: str
    word_count: int


@dataclass(frozen=True)
class GenerationResult:
    """Collection of generated continuations and runtime telemetry."""

    model_id: str
    device: str
    backend: str
    prompt_tokens: int
    elapsed_seconds: float
    continuations: List[ContinuationOption]


def _try_import_torch_transformers() -> Optional[tuple[Any, Any, Any]]:
    """Attempt to import torch and Hugging Face AutoModelForCausalLM/AutoTokenizer."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        return torch, AutoModelForCausalLM, AutoTokenizer
    except (ImportError, OSError):
        return None


class StoryEngine:
    """Loads a pretrained GPT-2 or GPT-Neo model and generates multiple continuations."""

    def __init__(self, model_id: str = "gpt2", device: Optional[str] = None) -> None:
        self.model_id = model_id
        self.backend = "numpy-safetensors"
        self._torch: Any = None
        self.tokenizer: Any = None
        self.model: Any = None
        self._numpy_runner: Optional[NumpyCausalLM] = None

        torch_stack = _try_import_torch_transformers()
        if torch_stack is not None:
            torch, auto_model_cls, auto_tok_cls = torch_stack
            self._torch = torch
            self.backend = "pytorch-transformers"
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

            self.tokenizer = auto_tok_cls.from_pretrained(model_id)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = auto_model_cls.from_pretrained(model_id)
            self.model.to(self.device)
            self.model.eval()
            self.max_context_tokens = int(
                getattr(self.model.config, "max_position_embeddings", 1024)
            )
        else:
            self.device = "cpu"
            self._numpy_runner = NumpyCausalLM(model_id=model_id)
            self.max_context_tokens = self._numpy_runner.max_context_tokens

    def _decode_candidates(self, raw_texts: List[str]) -> List[ContinuationOption]:
        seen_normalized: set[str] = set()
        options: List[ContinuationOption] = []

        for raw_text in raw_texts:
            cleaned = clean_continuation(raw_text)
            if not cleaned:
                cleaned = raw_text.strip()
            if not cleaned:
                continue

            norm_key = " ".join(cleaned.lower().split())
            if norm_key in seen_normalized:
                continue
            seen_normalized.add(norm_key)

            options.append(
                ContinuationOption(
                    index=len(options) + 1,
                    text=cleaned,
                    word_count=len(cleaned.split()),
                )
            )
        return options

    def generate_continuations(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """Generate one or more story continuations from a prompt."""
        cfg = config or GenerationConfig()
        start = time.perf_counter()

        num_sequences = max(1, min(4, int(cfg.num_continuations)))
        max_input_tokens = max(64, self.max_context_tokens - int(cfg.max_new_tokens))
        min_new = min(18, int(cfg.max_new_tokens))

        if self.backend == "pytorch-transformers" and self.model is not None:
            torch = self._torch
            if cfg.seed is not None:
                torch.manual_seed(cfg.seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(cfg.seed)

            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            prompt_token_len = int(input_ids.shape[1])

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=int(cfg.max_new_tokens),
                    min_new_tokens=min_new,
                    do_sample=True,
                    temperature=float(cfg.temperature),
                    top_k=int(cfg.top_k),
                    top_p=float(cfg.top_p),
                    repetition_penalty=float(cfg.repetition_penalty),
                    num_return_sequences=num_sequences,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            raw_texts = [
                self.tokenizer.decode(seq[prompt_token_len:], skip_special_tokens=True)
                for seq in outputs
            ]
        else:
            assert self._numpy_runner is not None
            prompt_ids = self._numpy_runner.encode(prompt, max_length=max_input_tokens)
            prompt_token_len = len(prompt_ids)
            generated_seqs = self._numpy_runner.generate(
                prompt_ids=prompt_ids,
                num_return_sequences=num_sequences,
                max_new_tokens=int(cfg.max_new_tokens),
                min_new_tokens=min_new,
                temperature=float(cfg.temperature),
                top_k=int(cfg.top_k),
                top_p=float(cfg.top_p),
                repetition_penalty=float(cfg.repetition_penalty),
                seed=cfg.seed,
            )
            raw_texts = [self._numpy_runner.decode(seq) for seq in generated_seqs]

        options = self._decode_candidates(raw_texts)
        elapsed = time.perf_counter() - start
        return GenerationResult(
            model_id=self.model_id,
            device=self.device,
            backend=self.backend,
            prompt_tokens=prompt_token_len,
            elapsed_seconds=elapsed,
            continuations=options,
        )
