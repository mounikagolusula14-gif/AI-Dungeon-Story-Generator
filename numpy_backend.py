"""Pure-NumPy + Safetensors causal LM backend for Hugging Face GPT-2 and GPT-Neo.

Used automatically when PyTorch cannot be loaded (for example, when Windows
Application Control blocks unsigned native DLLs). Downloads official pretrained
weights (`config.json`, `tokenizer.json`, `model.safetensors`) via
`huggingface_hub` and runs batched KV-cached autoregressive sampling.
"""

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from tokenizers import Tokenizer


def _gelu_new(x: np.ndarray) -> np.ndarray:
    """Exact Hugging Face `gelu_new` approximation."""
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _sample_next_tokens(
    logits: np.ndarray,
    generated_history: List[List[int]],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    eos_token_id: int,
    step_idx: int,
    min_new_tokens: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply repetition penalty, temperature, top-k, and top-p sampling per batch item."""
    batch_size, vocab_size = logits.shape
    next_tokens = np.empty(batch_size, dtype=np.int64)

    for b in range(batch_size):
        row = logits[b].astype(np.float64, copy=True)

        if repetition_penalty > 1.0 and generated_history[b]:
            for tok in set(generated_history[b]):
                if row[tok] < 0:
                    row[tok] *= repetition_penalty
                else:
                    row[tok] /= repetition_penalty

        if step_idx < min_new_tokens:
            row[eos_token_id] = -1e9

        temp = max(1e-5, float(temperature))
        row = row / temp

        if 0 < top_k < vocab_size:
            kth_idx = np.argpartition(row, -top_k)[-top_k:]
            masked = np.full(vocab_size, -np.inf, dtype=np.float64)
            masked[kth_idx] = row[kth_idx]
            row = masked

        probs = _softmax(row, axis=-1)

        if 0.0 < top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cumulative = np.cumsum(sorted_probs)
            keep_mask = cumulative - sorted_probs <= top_p
            keep_mask[0] = True
            filtered_idx = sorted_idx[keep_mask]
            filtered_probs = probs[filtered_idx]
            filtered_probs = filtered_probs / filtered_probs.sum()
            next_tokens[b] = int(rng.choice(filtered_idx, p=filtered_probs))
        else:
            next_tokens[b] = int(rng.choice(vocab_size, p=probs))

    return next_tokens


class NumpyCausalLM:
    """KV-cached NumPy inference runner for Hugging Face GPT-2 and GPT-Neo models."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        config_path = hf_hub_download(model_id, "config.json")
        tokenizer_path = hf_hub_download(model_id, "tokenizer.json")
        weights_path = hf_hub_download(model_id, "model.safetensors")

        with open(config_path, "r", encoding="utf-8") as fp:
            self.config: Dict[str, Any] = json.load(fp)

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        raw_weights = load_file(weights_path)
        self.weights: Dict[str, np.ndarray] = {
            (k[len("transformer.") :] if k.startswith("transformer.") else k): v.astype(
                np.float32, copy=False
            )
            for k, v in raw_weights.items()
        }

        self.model_type: str = self.config.get("model_type", "gpt2")
        if self.model_type not in ("gpt2", "gpt_neo"):
            raise ValueError(f"Unsupported model_type '{self.model_type}' for NumPy backend.")

        self.eos_token_id: int = int(self.config.get("eos_token_id", 50256))
        self.eps: float = float(self.config.get("layer_norm_epsilon", 1e-5))
        self.n_embd: int = int(self.config.get("n_embd", self.config.get("hidden_size", 768)))
        self.n_layer: int = int(self.config.get("n_layer", self.config.get("num_layers", 12)))
        self.n_head: int = int(self.config.get("n_head", self.config.get("num_heads", 12)))
        self.head_dim: int = self.n_embd // self.n_head
        self.max_context_tokens: int = int(
            self.config.get("n_positions", self.config.get("max_position_embeddings", 1024))
        )
        self.attention_layers: List[str] = self.config.get(
            "attention_layers", ["global"] * self.n_layer
        )
        self.window_size: int = int(self.config.get("window_size", 256))

        self.wte = self.weights["wte.weight"]
        self.wpe = self.weights["wpe.weight"]
        self.ln_f_w = self.weights["ln_f.weight"]
        self.ln_f_b = self.weights["ln_f.bias"]

    def encode(self, text: str, max_length: int) -> List[int]:
        """Tokenize text and keep the trailing `max_length` tokens to preserve recent context."""
        ids = self.tokenizer.encode(text).ids
        if len(ids) > max_length:
            ids = ids[-max_length:]
        return ids

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text, skipping special tokens."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def _gpt2_block(
        self,
        x: np.ndarray,
        layer_idx: int,
        past_kv: Optional[Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        p = f"h.{layer_idx}"
        bsz, seq_len, _ = x.shape

        h = _layer_norm(x, self.weights[f"{p}.ln_1.weight"], self.weights[f"{p}.ln_1.bias"], self.eps)
        qkv = h @ self.weights[f"{p}.attn.c_attn.weight"] + self.weights[f"{p}.attn.c_attn.bias"]
        q, k, v = np.split(qkv, 3, axis=-1)

        q = q.reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        if past_kv is not None:
            k = np.concatenate([past_kv[0], k], axis=2)
            v = np.concatenate([past_kv[1], v], axis=2)

        total_len = k.shape[2]
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)

        if seq_len > 1:
            past_len = total_len - seq_len
            causal_mask = np.triu(np.ones((seq_len, total_len), dtype=bool), k=past_len + 1)
            scores = np.where(causal_mask[None, None, :, :], -1e9, scores)

        probs = _softmax(scores, axis=-1)
        attn_out = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.n_embd)
        attn_out = (
            attn_out @ self.weights[f"{p}.attn.c_proj.weight"]
            + self.weights[f"{p}.attn.c_proj.bias"]
        )
        x = x + attn_out

        h2 = _layer_norm(
            x, self.weights[f"{p}.ln_2.weight"], self.weights[f"{p}.ln_2.bias"], self.eps
        )
        mlp_h = _gelu_new(
            h2 @ self.weights[f"{p}.mlp.c_fc.weight"] + self.weights[f"{p}.mlp.c_fc.bias"]
        )
        mlp_out = (
            mlp_h @ self.weights[f"{p}.mlp.c_proj.weight"] + self.weights[f"{p}.mlp.c_proj.bias"]
        )
        return x + mlp_out, (k, v)

    def _gpt_neo_block(
        self,
        x: np.ndarray,
        layer_idx: int,
        past_kv: Optional[Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        p = f"h.{layer_idx}"
        bsz, seq_len, _ = x.shape

        h = _layer_norm(x, self.weights[f"{p}.ln_1.weight"], self.weights[f"{p}.ln_1.bias"], self.eps)
        q = h @ self.weights[f"{p}.attn.attention.q_proj.weight"].T
        k = h @ self.weights[f"{p}.attn.attention.k_proj.weight"].T
        v = h @ self.weights[f"{p}.attn.attention.v_proj.weight"].T

        q = q.reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        if past_kv is not None:
            k = np.concatenate([past_kv[0], k], axis=2)
            v = np.concatenate([past_kv[1], v], axis=2)

        total_len = k.shape[2]
        # Note: GPT-Neo does not scale attention scores by 1 / sqrt(head_dim).
        scores = np.matmul(q, k.transpose(0, 1, 3, 2))

        past_len = total_len - seq_len
        q_pos = np.arange(past_len, total_len)[:, None]
        k_pos = np.arange(total_len)[None, :]
        invalid = k_pos > q_pos
        if self.attention_layers[layer_idx] == "local":
            invalid = invalid | ((q_pos - k_pos) >= self.window_size)
        scores = np.where(invalid[None, None, :, :], -1e9, scores)

        probs = _softmax(scores, axis=-1)
        attn_out = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.n_embd)
        attn_out = (
            attn_out @ self.weights[f"{p}.attn.attention.out_proj.weight"].T
            + self.weights[f"{p}.attn.attention.out_proj.bias"]
        )
        x = x + attn_out

        h2 = _layer_norm(
            x, self.weights[f"{p}.ln_2.weight"], self.weights[f"{p}.ln_2.bias"], self.eps
        )
        mlp_h = _gelu_new(
            h2 @ self.weights[f"{p}.mlp.c_fc.weight"].T + self.weights[f"{p}.mlp.c_fc.bias"]
        )
        mlp_out = (
            mlp_h @ self.weights[f"{p}.mlp.c_proj.weight"].T + self.weights[f"{p}.mlp.c_proj.bias"]
        )
        return x + mlp_out, (k, v)

    def _forward(
        self,
        input_ids: np.ndarray,
        past_key_values: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        bsz, seq_len = input_ids.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        positions = np.arange(past_len, past_len + seq_len)

        x = self.wte[input_ids] + self.wpe[positions][None, :, :]
        new_kv: List[Tuple[np.ndarray, np.ndarray]] = []
        block_fn = self._gpt_neo_block if self.model_type == "gpt_neo" else self._gpt2_block

        for idx in range(self.n_layer):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, kv = block_fn(x, idx, layer_past)
            new_kv.append(kv)

        x = _layer_norm(x, self.ln_f_w, self.ln_f_b, self.eps)
        last_hidden = x[:, -1, :]
        logits = last_hidden @ self.wte.T
        return logits, new_kv

    def generate(
        self,
        prompt_ids: List[int],
        num_return_sequences: int,
        max_new_tokens: int,
        min_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        seed: Optional[int] = None,
    ) -> List[List[int]]:
        """Generate `num_return_sequences` continuations from `prompt_ids` using KV cache."""
        rng = np.random.default_rng(seed)

        # Prefill prompt once with batch_size = 1
        prompt_arr = np.asarray([prompt_ids], dtype=np.int64)
        logits, past_kv = self._forward(prompt_arr, past_key_values=None)

        # Broadcast KV cache and first logits across all requested continuations
        if num_return_sequences > 1:
            logits = np.repeat(logits, num_return_sequences, axis=0)
            past_kv = [
                (
                    np.repeat(k, num_return_sequences, axis=0),
                    np.repeat(v, num_return_sequences, axis=0),
                )
                for k, v in past_kv
            ]

        generated: List[List[int]] = [[] for _ in range(num_return_sequences)]
        finished = [False] * num_return_sequences

        for step in range(max_new_tokens):
            next_tokens = _sample_next_tokens(
                logits=logits,
                generated_history=generated,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=self.eos_token_id,
                step_idx=step,
                min_new_tokens=min_new_tokens,
                rng=rng,
            )

            for b in range(num_return_sequences):
                if not finished[b]:
                    tok = int(next_tokens[b])
                    if tok == self.eos_token_id:
                        finished[b] = True
                    else:
                        generated[b].append(tok)

            if all(finished) or step == max_new_tokens - 1:
                break

            step_input = next_tokens[:, None]
            logits, past_kv = self._forward(step_input, past_key_values=past_kv)

        return generated
