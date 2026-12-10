"""Irodori-TTS v5 Small の CPU 高速推論サーバー (4 vCPU AVX2 / 8GB RAM VM 向け)。

POST /v1/audio/speech (OpenAI / speech.cpp 互換 + v5 拡張) と GET /health を提供する。

主な最適化:
- meta デバイス構築 + int8-weight-only safetensors からの 1 層ずつストリーミング量子化 (低ピーク RAM)
- FBGEMM AVX2 qint8 動的量子化 (DiT blocks / ModernBERT x2 / DurationPredictor)
- JointAttention の Q/K/V/Gate 融合 + SwiGLU の w1/w3 融合 + RoPE 事前計算 + F.rms_norm
- ModernBERT 埋め込みの bf16 保持 + 未使用エンコーダ (speaker_encoder / prefix_encoder) の削除
- 1 回エンコードの再利用 (6x -> 1x) + style/voice caption の LRU キャッシュ + tofu 話者 KV 事前投影キャッシュ
- alternating CFG のバッチパック (batch=2 / batch=3) + Sway タイムスケジュール
- DACVAE デコーダの ONNX Runtime FP32 実行 (62 層の weight_norm 除去済み) + デコード前の無音末尾トリム
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import io
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


class _BF16Embedding(nn.Module):
    """語彙埋め込みを bf16 で保持して RAM を半減し、参照したトークンだけ fp32 に戻す。"""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", weight.to(torch.bfloat16).contiguous())
        self.num_embeddings, self.embedding_dim = weight.shape

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight).float()


class _FastJointAttention(nn.Module):
    """Q/K/V/Gate 融合・事前計算 RoPE・F.rms_norm・空条件スキップを備えた JointAttention。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        qkvg_q: nn.Module,
        wo_q: nn.Module,
        wk_text: nn.Module,
        wv_text: nn.Module,
        wk_speaker: nn.Module,
        wv_speaker: nn.Module,
        wk_voice: nn.Module,
        wv_voice: nn.Module,
        wk_style: nn.Module,
        wv_style: nn.Module,
        q_norm: nn.Module,
        k_norm: nn.Module,
        max_frames: int = 1600,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkvg = qkvg_q
        self.wo = wo_q
        self.wk_text = wk_text
        self.wv_text = wv_text
        self.wk_speaker = wk_speaker
        self.wv_speaker = wv_speaker
        self.wk_voice = wk_voice
        self.wv_voice = wv_voice
        self.wk_style = wk_style
        self.wv_style = wv_style
        self.q_norm = q_norm
        self.k_norm = k_norm

        inv = 10000.0 ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        pos = torch.arange(max_frames).float()
        ang = torch.outer(pos, inv)
        self.register_buffer("rope_cos", ang.cos()[None, :, None, :], persistent=False)
        self.register_buffer("rope_sin", ang.sin()[None, :, None, :], persistent=False)

    def _apply_half_rope(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        h2 = self.heads // 2
        a = x[:, :, :h2, :]
        b = x[:, :, h2:, :]
        cos = self.rope_cos[:, :seq]
        sin = self.rope_sin[:, :seq]
        x0, x1 = a[..., 0::2], a[..., 1::2]
        rot = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), -1).flatten(-2)
        return torch.cat((rot, b), dim=2)

    def _rms(self, x: torch.Tensor, norm_mod: nn.Module) -> torch.Tensor:
        return F.rms_norm(x, (self.head_dim,), None, norm_mod.eps) * norm_mod.weight

    def project_cond_pair(self, name: str, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        head_shape = (self.heads, self.head_dim)
        wk = getattr(self, "wk_" + name)
        wv = getattr(self, "wv_" + name)
        k = self._rms(wk(state).unflatten(-1, head_shape), self.k_norm)
        v = wv(state).unflatten(-1, head_shape)
        return k, v

    def forward_fast(
        self,
        x: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v, g = self.qkvg(x).chunk(4, dim=-1)
        q = self._apply_half_rope(self._rms(q.reshape(b, n, self.heads, self.head_dim), self.q_norm))
        k = self._apply_half_rope(self._rms(k.reshape(b, n, self.heads, self.head_dim), self.k_norm))
        v = v.reshape(b, n, self.heads, self.head_dim)
        all_k = torch.cat((k, ctx_k), dim=1).transpose(1, 2)
        all_v = torch.cat((v, ctx_v), dim=1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), all_k, all_v, attn_mask=attn_mask)
        y = y.transpose(1, 2).reshape(b, n, d) * torch.sigmoid(g)
        return self.wo(y)


class _FastSwiGLU(nn.Module):
    """w1 と w3 を 1 つの FBGEMM 線形層に融合した SwiGLU。"""

    def __init__(self, w13_q: nn.Module, w2_q: nn.Module) -> None:
        super().__init__()
        self.w13 = w13_q
        self.w2 = w2_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(a) * b)


def _fast_adaln(adaln: nn.Module, x: torch.Tensor, cond_embed_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """バッチ間で共通の timestep 埋め込み (1, 1, 3*D) から AdaLN を 1 回だけ計算して適用する。"""
    shift, scale, gate = cond_embed_1.chunk(3, dim=-1)
    shift = adaln.shift_up(adaln.shift_down(F.silu(shift))) + shift
    scale = adaln.scale_up(adaln.scale_down(F.silu(scale))) + scale
    gate = adaln.gate_up(adaln.gate_down(F.silu(gate))) + gate
    h = F.rms_norm(x, (x.shape[-1],), None, adaln.eps)
    h = h * (1.0 + scale) + shift
    return h, torch.tanh(gate)


def _quantize_linear(weight_fp32: torch.Tensor, bias_fp32: torch.Tensor | None = None) -> nn.Module:
    lin = nn.Linear(weight_fp32.shape[1], weight_fp32.shape[0], bias=(bias_fp32 is not None))
    with torch.no_grad():
        lin.weight.copy_(weight_fp32)
        if bias_fp32 is not None:
            lin.bias.copy_(bias_fp32)
    lin.qconfig = torch.ao.quantization.default_dynamic_qconfig
    return torch.ao.nn.quantized.dynamic.Linear.from_float(lin)


class IrodoriV5CPUEngine:
    SAMPLE_RATE = 48000
    HOP_LENGTH = 1920  # 48000 / 25 fps

    def __init__(
        self,
        *,
        irodori_repo: str,
        checkpoint: str,
        voice_embed_path: str,
        dacvae_onnx_path: str,
        threads: int = 4,
        default_steps: int = 10,
        default_schedule: str = "sway",
        default_sway_coeff: float = -0.8,
        default_guidance_mode: str = "alternating",
    ) -> None:
        if irodori_repo not in sys.path:
            sys.path.insert(0, irodori_repo)

        torch.set_num_threads(threads)
        torch.backends.quantized.engine = "fbgemm"

        from transformers.models.modernbert.modeling_modernbert import ModernBertRotaryEmbedding

        from irodori_tts.audio_io import find_flattening_point
        from irodori_tts.checkpoint import (
            load_tokenizer,
            read_export_header,
            read_v5_model_config,
            split_export_config,
        )
        from irodori_tts.conditions import Conditions
        from irodori_tts.duration_units import scope_token_pairs
        from irodori_tts.guidance import CfgGuidance
        from irodori_tts.inference_runtime import download_hf_checkpoint
        from irodori_tts.model import TextToLatentRFDiT
        from irodori_tts.rf import _tag_coefficients, _time_schedule, draw_initial_noise
        from irodori_tts.speaker_inversion import (
            load_speaker_inversion_payload,
            speaker_inversion_batch_tensors,
        )
        from irodori_tts.text_normalization import normalize_text
        from irodori_tts.tokenizer import encode_text_conditions

        self._Conditions = Conditions
        self._CfgGuidance = CfgGuidance
        self._time_schedule = _time_schedule
        self._tag_coefficients = _tag_coefficients
        self._draw_initial_noise = draw_initial_noise
        self._find_flattening_point = find_flattening_point
        self._normalize_text = normalize_text
        self._encode_text_conditions = encode_text_conditions

        self.default_steps = default_steps
        self.default_schedule = default_schedule
        self.default_sway_coeff = default_sway_coeff
        self.default_guidance_mode = default_guidance_mode
        self._lock = threading.Lock()
        self._req_count = 0

        # style_caption / voice_caption のエンコード済み状態 + KV 投影の LRU キャッシュ
        self._style_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]] = OrderedDict()
        self._voice_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]] = OrderedDict()
        self._cache_max = 64

        t0 = time.perf_counter()
        ckpt_path = download_hf_checkpoint(checkpoint)
        _, flat_cfg, text_encoder_cfg = read_export_header(ckpt_path)
        model_cfg_dict, _ = split_export_config(flat_cfg)
        model_cfg = read_v5_model_config(model_cfg_dict)
        self.model_cfg = model_cfg
        self.max_text_len = int(flat_cfg.get("max_text_len", 1024))
        self.max_voice_len = int(flat_cfg.get("max_voice_len", 256))
        self.max_style_len = int(flat_cfg.get("max_style_len", 256))
        self.max_clip_frames = int((flat_cfg.get("sampling") or {}).get("max_clip_frames", 1500))

        with torch.device("meta"):
            model = TextToLatentRFDiT(
                model_cfg,
                pretrained_backbone_config=text_encoder_cfg,
                load_pretrained_backbone_weights=False,
            )
        model.speaker_encoder = nn.Identity()
        model.prefix_encoder = nn.Identity()

        # 1 層ずつストリーミング読み込み + 融合 + FBGEMM qint8 量子化
        with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
            all_keys = set(sf.keys())

            def get_weight(prefix: str) -> torch.Tensor:
                qkey = f"{prefix}._weight_qdata"
                skey = f"{prefix}._weight_scale"
                if qkey in all_keys:
                    return sf.get_tensor(qkey).float() * sf.get_tensor(skey).float()
                return sf.get_tensor(f"{prefix}.weight").float()

            def get_bias(prefix: str) -> torch.Tensor | None:
                bkey = f"{prefix}.bias"
                return sf.get_tensor(bkey).float() if bkey in all_keys else None

            def get_linear_q(prefix: str) -> nn.Module:
                w = get_weight(prefix)
                b = get_bias(prefix)
                q = _quantize_linear(w, b)
                del w, b
                return q

            def materialize_plain(module: nn.Module, prefix: str) -> None:
                for name, _ in list(module.named_parameters(recurse=False)):
                    key = f"{prefix}.{name}" if prefix else name
                    t = sf.get_tensor(key).float()
                    setattr(module, name, nn.Parameter(t, requires_grad=False))
                for name, _ in list(module.named_buffers(recurse=False)):
                    key = f"{prefix}.{name}" if prefix else name
                    if key in all_keys:
                        module.register_buffer(name, sf.get_tensor(key))

            for i, block in enumerate(model.blocks):
                p = f"blocks.{i}"
                ap = f"{p}.attention"
                for sub_name in ("attention_adaln", "mlp_adaln"):
                    sub = getattr(block, sub_name)
                    for cname, child in sub.named_modules():
                        if cname:
                            materialize_plain(child, f"{p}.{sub_name}.{cname}")
                materialize_plain(block.attention.q_norm, f"{ap}.q_norm")
                materialize_plain(block.attention.k_norm, f"{ap}.k_norm")
                qkvg_w = torch.cat(
                    [
                        get_weight(f"{ap}.wq"),
                        get_weight(f"{ap}.wk"),
                        get_weight(f"{ap}.wv"),
                        get_weight(f"{ap}.gate"),
                    ],
                    dim=0,
                )
                qkvg_q = _quantize_linear(qkvg_w)
                del qkvg_w
                block.attention = _FastJointAttention(
                    model_cfg.model_dim,
                    model_cfg.num_heads,
                    qkvg_q,
                    get_linear_q(f"{ap}.wo"),
                    get_linear_q(f"{ap}.wk_text"),
                    get_linear_q(f"{ap}.wv_text"),
                    get_linear_q(f"{ap}.wk_speaker"),
                    get_linear_q(f"{ap}.wv_speaker"),
                    get_linear_q(f"{ap}.wk_voice"),
                    get_linear_q(f"{ap}.wv_voice"),
                    get_linear_q(f"{ap}.wk_style"),
                    get_linear_q(f"{ap}.wv_style"),
                    block.attention.q_norm,
                    block.attention.k_norm,
                    max_frames=self.max_clip_frames + 64,
                )
                mp = f"{p}.mlp"
                w13_w = torch.cat([get_weight(f"{mp}.w1"), get_weight(f"{mp}.w3")], dim=0)
                w13_q = _quantize_linear(w13_w)
                del w13_w
                block.mlp = _FastSwiGLU(w13_q, get_linear_q(f"{mp}.w2"))

            quant_prefixes = (
                "pretrained_text_backbone.",
                "pretrained_caption_backbone.",
                "duration_predictor.",
            )

            def load_tree(mod: nn.Module, prefix: str = "") -> None:
                for cname, child in list(mod.named_children()):
                    full = f"{prefix}.{cname}" if prefix else cname
                    if full in ("blocks", "speaker_encoder", "prefix_encoder"):
                        continue
                    if isinstance(child, nn.Embedding):
                        w = sf.get_tensor(f"{full}.weight")
                        if w.numel() > 1_000_000:
                            setattr(mod, cname, _BF16Embedding(w))
                        else:
                            emb = nn.Embedding(
                                child.num_embeddings,
                                child.embedding_dim,
                                padding_idx=child.padding_idx,
                            )
                            with torch.no_grad():
                                emb.weight.copy_(w.float())
                            setattr(mod, cname, emb)
                        del w
                    elif isinstance(child, nn.Linear) and full.startswith(quant_prefixes):
                        setattr(mod, cname, get_linear_q(full))
                    elif isinstance(child, nn.Linear):
                        w = get_weight(full)
                        b = get_bias(full)
                        lin = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None))
                        with torch.no_grad():
                            lin.weight.copy_(w)
                            if b is not None:
                                lin.bias.copy_(b)
                        setattr(mod, cname, lin)
                        del w, b
                    else:
                        materialize_plain(child, full)
                        load_tree(child, full)

            load_tree(model)

        # meta デバイスで作った非永続バッファを CPU 上で正しく復元する
        for bb in (model.pretrained_text_backbone.backbone, model.pretrained_caption_backbone.backbone):
            bb.rotary_emb = ModernBertRotaryEmbedding(config=bb.config)

        if model.duration_predictor is not None:
            pairs = scope_token_pairs(model_cfg.text_special_tokens_resolved, model_cfg.text_vocab_size)
            model.duration_predictor.register_buffer(
                "scope_open_ids", torch.tensor([o for o, _ in pairs]), persistent=False
            )
            model.duration_predictor.register_buffer(
                "scope_close_ids", torch.tensor([c for _, c in pairs]), persistent=False
            )

        for mod in model.modules():
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and buf.device.type == "meta":
                    raise RuntimeError(f"Unmaterialized meta buffer: {mod.__class__.__name__}.{bname}")
            for pname, param in list(mod.named_parameters(recurse=False)):
                if param is not None and param.device.type == "meta":
                    raise RuntimeError(f"Unmaterialized meta param: {mod.__class__.__name__}.{pname}")

        model.eval()
        self.model = model
        self.tokenizer = load_tokenizer(ckpt_path, model_cfg)

        # トウフ話者埋め込みと全 12 層の投影 KV を事前計算して常駐キャッシュ
        spk_emb = load_speaker_inversion_payload(voice_embed_path)["speaker_embedding"]
        self._spk_state, self._spk_mask = speaker_inversion_batch_tensors(
            spk_emb, batch_size=1, device=torch.device("cpu"), dtype=torch.float32
        )
        with torch.inference_mode():
            self._spk_kv = [
                block.attention.project_cond_pair("speaker", self._spk_state)
                for block in self.model.blocks
            ]

        # DACVAE デコーダ (ONNX Runtime FP32, weight_norm 除去済み)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # アリーナは速いが、最長入力のピーク分を確保したまま手放さない (長文 1 回で常駐 RSS が +3GB 残る)。
        # アリーナは残したまま、毎回の Run の終わりに縮めて OS に返す
        self._dacvae_run_opts = ort.RunOptions()
        self._dacvae_run_opts.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        self._dacvae = ort.InferenceSession(
            dacvae_onnx_path, sess_options=so, providers=["CPUExecutionProvider"]
        )

        self._zero_cap = torch.zeros(1, 1, model_cfg.caption_dim)
        self._zero_cap_mask = torch.zeros(1, 1, dtype=torch.bool)
        self._zero_spk = torch.zeros(1, 1, model_cfg.speaker_dim)
        self._zero_spk_mask = torch.zeros(1, 1, dtype=torch.bool)
        self._zero_prefix = torch.zeros(1, 1, model_cfg.prefix_dim)
        self._zero_prefix_mask = torch.zeros(1, 1, dtype=torch.bool)
        self._zero_prefix_pos = torch.zeros(1, 1, dtype=torch.long)
        self._zero_target_start = torch.zeros(1, dtype=torch.long)

        gc.collect()
        _malloc_trim()
        print(
            f"[irodori-v5] loaded in {time.perf_counter() - t0:.1f}s | RSS={_rss_mb():.0f}MB",
            flush=True,
        )

    def _get_style(
        self, style_caption: str, style_ids: torch.Tensor, style_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        hit = self._style_cache.get(style_caption)
        if hit is not None:
            self._style_cache.move_to_end(style_caption)
            return hit
        state = self.model.style_norm(
            self.model._encode_tokens(
                self.model.style_encoder,
                self.model.pretrained_caption_backbone,
                style_ids,
                style_mask,
            )
        )
        kv = [block.attention.project_cond_pair("style", state) for block in self.model.blocks]
        entry = (state, style_mask, kv)
        self._style_cache[style_caption] = entry
        if len(self._style_cache) > self._cache_max:
            self._style_cache.popitem(last=False)
        return entry

    def _get_voice(
        self, voice_caption: str, voice_ids: torch.Tensor, voice_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        hit = self._voice_cache.get(voice_caption)
        if hit is not None:
            self._voice_cache.move_to_end(voice_caption)
            return hit
        state = self.model.caption_norm(
            self.model._encode_tokens(
                self.model.caption_encoder,
                self.model.pretrained_caption_backbone,
                voice_ids,
                voice_mask,
            )
        )
        kv = [block.attention.project_cond_pair("voice", state) for block in self.model.blocks]
        entry = (state, voice_mask, kv)
        self._voice_cache[voice_caption] = entry
        if len(self._voice_cache) > self._cache_max:
            self._voice_cache.popitem(last=False)
        return entry

    def _eval_velocity(
        self,
        x_in: torch.Tensor,
        t_scalar: float,
        ctx_k: list[torch.Tensor],
        ctx_v: list[torch.Tensor],
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        tt = torch.tensor([t_scalar], dtype=torch.float32)
        cond_embed_1 = self.model._timestep_condition(tt, None, torch.float32)
        h = self.model.in_proj(x_in)
        for i, block in enumerate(self.model.blocks):
            ha, ag = _fast_adaln(block.attention_adaln, h, cond_embed_1)
            h = h + ag * block.attention.forward_fast(ha, ctx_k[i], ctx_v[i], attn_mask)
            hm, mg = _fast_adaln(block.mlp_adaln, h, cond_embed_1)
            h = h + mg * block.mlp(hm)
        h = F.rms_norm(h, (h.shape[-1],), None, self.model.out_norm.eps) * self.model.out_norm.weight
        return self.model.out_proj(h)

    @torch.inference_mode()
    def synthesize(self, body: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        raw_text = str(body.get("input") or "").strip()
        if not raw_text:
            raise ValueError("input is empty")
        text = self._normalize_text(raw_text).strip()
        if not text:
            raise ValueError("normalized input is empty")

        style_caption = str(body.get("style_caption") or body.get("instructions") or "").strip()
        voice_caption = str(body.get("voice_caption") or "").strip()

        speed = float(body.get("speed") or 1.0)
        speed = min(max(speed, 0.5), 2.0)
        duration_scale = 1.0 / speed
        if body.get("duration_scale") is not None:
            duration_scale = min(max(float(body["duration_scale"]), 0.5), 2.0)

        manual_seconds = body.get("seconds")
        if manual_seconds is not None:
            manual_seconds = min(max(float(manual_seconds), 0.5), 60.0)

        seed = int(body.get("seed", 1))
        num_steps = int(body.get("steps") or self.default_steps)
        num_steps = min(max(num_steps, 4), 40)

        schedule = str(body.get("schedule") or self.default_schedule).strip().lower()
        if schedule not in ("linear", "sway"):
            schedule = "sway"
        sway_coeff = float(
            self.default_sway_coeff if body.get("sway_coeff") is None else body["sway_coeff"]
        )
        guidance_mode = str(
            body.get("cfg_guidance_mode") or self.default_guidance_mode
        ).strip().lower()
        if guidance_mode not in ("alternating", "independent"):
            guidance_mode = "alternating"

        guidance = self._CfgGuidance(
            scale_text=float(body.get("cfg_scale_text", 3.0)),
            scale_speaker=float(body.get("cfg_scale_speaker", 5.0)),
            scale_voice=float(body.get("cfg_scale_voice", 3.0)),
            scale_style=float(body.get("cfg_scale_style", 5.0)),
            scale_tag=float(body.get("cfg_scale_tag", 5.0)),
        )

        with self._lock:
            t0 = time.perf_counter()
            batch = self._encode_text_conditions(
                self.tokenizer,
                [text],
                [voice_caption],
                [style_caption],
                max_text_len=self.max_text_len,
                max_voice_len=self.max_voice_len,
                max_style_len=self.max_style_len,
                caption_tokenizer=self.tokenizer,
                include_untagged_text=True,
            )
            text_ids, text_mask = batch["text_ids"], batch["text_mask"]
            text_state = self.model.encode_text(text_ids, text_mask)

            has_style = bool(style_caption)
            has_voice = bool(voice_caption)
            has_speaker = not has_voice

            if has_style:
                style_state, style_mask, style_kv = self._get_style(
                    style_caption, batch["style_ids"], batch["style_mask"]
                )
            else:
                style_state, style_mask, style_kv = self._zero_cap, self._zero_cap_mask, None

            if has_voice:
                voice_state, voice_mask, voice_kv = self._get_voice(
                    voice_caption, batch["voice_ids"], batch["voice_mask"]
                )
                spk_state, spk_mask, spk_kv = self._zero_spk, self._zero_spk_mask, None
            else:
                voice_state, voice_mask, voice_kv = self._zero_cap, self._zero_cap_mask, None
                spk_state, spk_mask, spk_kv = self._spk_state, self._spk_mask, self._spk_kv

            cond = self._Conditions(
                text_state,
                text_mask,
                spk_state,
                spk_mask,
                voice_state,
                voice_mask,
                style_state,
                style_mask,
                self._zero_prefix,
                self._zero_prefix_mask,
                self._zero_prefix_pos,
                self._zero_target_start,
            )

            if manual_seconds is not None:
                target_frames = max(
                    13,
                    min(self.max_clip_frames, math.ceil(manual_seconds * self.SAMPLE_RATE / self.HOP_LENGTH)),
                )
            else:
                log_frames = self.model.duration_log_frames(cond, text_ids)
                predicted_frames = float(torch.expm1(log_frames).float().item())
                target_frames = max(
                    13, min(self.max_clip_frames, int(round(predicted_frames * duration_scale)))
                )

            untagged_mask = batch.get("untagged_mask")
            has_tag = untagged_mask is not None and bool(untagged_mask.any())
            untagged_state = None
            if has_tag and guidance.needs_tag_branch:
                cond, untagged_state, untagged_mask = self.model.encode_untagged_text(
                    cond, batch["untagged_ids"], untagged_mask, torch.tensor([0])
                )
                text_state, text_mask = cond.text, cond.text_mask

            text_kv = [
                block.attention.project_cond_pair("text", text_state) for block in self.model.blocks
            ]
            untagged_kv = (
                [block.attention.project_cond_pair("text", untagged_state) for block in self.model.blocks]
                if untagged_state is not None
                else None
            )

            n_layers = len(self.model.blocks)

            def build_ctx(drop: str | None) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
                k_list, v_list = [], []
                masks = [torch.ones(1, target_frames, dtype=torch.bool)]
                for l in range(n_layers):
                    ks = [untagged_kv[l][0] if drop == "tag" else text_kv[l][0]]
                    vs = [untagged_kv[l][1] if drop == "tag" else text_kv[l][1]]
                    if has_speaker and spk_kv is not None:
                        ks.append(spk_kv[l][0])
                        vs.append(spk_kv[l][1])
                    if has_voice and voice_kv is not None:
                        ks.append(voice_kv[l][0])
                        vs.append(voice_kv[l][1])
                    if has_style and style_kv is not None:
                        ks.append(style_kv[l][0])
                        vs.append(style_kv[l][1])
                    k_list.append(torch.cat(ks, dim=1))
                    v_list.append(torch.cat(vs, dim=1))

                tm = (
                    torch.zeros_like(text_mask)
                    if drop == "text"
                    else (untagged_mask if drop == "tag" else text_mask)
                )
                masks.append(tm)
                if has_speaker:
                    masks.append(torch.zeros_like(spk_mask) if drop == "speaker" else spk_mask)
                if has_voice:
                    masks.append(torch.zeros_like(voice_mask) if drop == "voice" else voice_mask)
                if has_style:
                    masks.append(torch.zeros_like(style_mask) if drop == "style" else style_mask)
                return k_list, v_list, torch.cat(masks, dim=1)

            scales: dict[str, float] = {}
            if guidance.scale_text > 0:
                scales["text"] = guidance.scale_text
            if has_speaker and guidance.scale_speaker > 0:
                scales["speaker"] = guidance.scale_speaker
            if has_voice and guidance.scale_voice > 0:
                scales["voice"] = guidance.scale_voice
            if has_style and guidance.scale_style > 0:
                scales["style"] = guidance.scale_style

            t_sched = self._time_schedule(num_steps, schedule, sway_coeff, torch.device("cpu"))
            times = t_sched[:-1].tolist()
            tag_coefs = (
                self._tag_coefficients(guidance, scales.get("text", 0.0), times)
                if untagged_kv is not None
                else [0.0] * num_steps
            )
            min_t = {
                "text": guidance.min_t,
                "speaker": guidance.min_t,
                "voice": guidance.min_t_voice,
                "style": guidance.min_t_style,
            }
            alt_names = [n for n in ("text", "speaker", "voice", "style") if n in scales]

            ctx_cond = build_ctx(None)
            ctx_map = {n: build_ctx(n) for n in alt_names}
            if untagged_kv is not None:
                ctx_map["tag"] = build_ctx("tag")

            cond_mask_sdpa = None if bool(ctx_cond[2].all()) else ctx_cond[2][:, None, None, :]

            packed_cache: dict[tuple[str, ...], tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]] = {}

            def get_packed(names: tuple[str, ...]) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
                hit = packed_cache.get(names)
                if hit is not None:
                    return hit
                pk = [
                    torch.cat([ctx_cond[0][l]] + [ctx_map[n][0][l] for n in names], dim=0)
                    for l in range(n_layers)
                ]
                pv = [
                    torch.cat([ctx_cond[1][l]] + [ctx_map[n][1][l] for n in names], dim=0)
                    for l in range(n_layers)
                ]
                pm = torch.cat([ctx_cond[2]] + [ctx_map[n][2] for n in names], dim=0)[:, None, None, :]
                packed_cache[names] = (pk, pv, pm)
                return pk, pv, pm

            x_t, _, _ = self._draw_initial_noise(
                seed,
                (1, target_frames, self.model_cfg.latent_dim),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )

            t_samp = time.perf_counter()
            for i in range(num_steps):
                t = times[i]
                t_next = float(t_sched[i + 1].item())
                active = [n for n in alt_names if min_t[n] <= t <= guidance.max_t]
                tag_active = tag_coefs[i] != 0.0

                if not active and not tag_active:
                    v = self._eval_velocity(x_t, t, ctx_cond[0], ctx_cond[1], cond_mask_sdpa)
                elif guidance_mode == "independent":
                    pack_names = tuple(active) + (("tag",) if tag_active else ())
                    pk, pv, pm = get_packed(pack_names)
                    v_all = self._eval_velocity(x_t.repeat(1 + len(pack_names), 1, 1), t, pk, pv, pm)
                    v_full = v_all[0:1]
                    v = v_full
                    for idx, name in enumerate(pack_names, start=1):
                        sc = tag_coefs[i] if name == "tag" else scales[name]
                        v = v + sc * (v_full - v_all[idx : idx + 1])
                else:
                    turns = [n for n in alt_names if n in active or (n == "text" and tag_active)]
                    name = turns[i % len(turns)]
                    if name == "text" and tag_active and name in active:
                        pk, pv, pm = get_packed(("text", "tag"))
                        v_all = self._eval_velocity(x_t.repeat(3, 1, 1), t, pk, pv, pm)
                        v = (
                            v_all[0:1]
                            + scales["text"] * (v_all[0:1] - v_all[1:2])
                            + tag_coefs[i] * (v_all[0:1] - v_all[2:3])
                        )
                    elif name == "text" and tag_active:
                        pk, pv, pm = get_packed(("tag",))
                        v_all = self._eval_velocity(x_t.repeat(2, 1, 1), t, pk, pv, pm)
                        v = v_all[0:1] + tag_coefs[i] * (v_all[0:1] - v_all[1:2])
                    else:
                        pk, pv, pm = get_packed((name,))
                        v_all = self._eval_velocity(x_t.repeat(2, 1, 1), t, pk, pv, pm)
                        v = v_all[0:1] + scales[name] * (v_all[0:1] - v_all[1:2])

                x_t = x_t + v * (t_next - t)
            samp_s = time.perf_counter() - t_samp

            # デコード前に末尾の平坦フレームを切り落として DACVAE 時間を削減する
            t_dec = time.perf_counter()
            flat_frame = int(self._find_flattening_point(x_t[0]))
            keep_frames = target_frames
            trim_samples = target_frames * self.HOP_LENGTH
            if flat_frame > 0 and flat_frame < target_frames:
                keep_frames = min(target_frames, flat_frame + 4)
                trim_samples = flat_frame * self.HOP_LENGTH

            z_np = x_t[:, :keep_frames].transpose(1, 2).contiguous().numpy().astype(np.float32)
            audio = self._dacvae.run(None, {"z": z_np}, self._dacvae_run_opts)[0][0, 0]
            audio = np.clip(audio[:trim_samples], -1.0, 1.0)
            dec_s = time.perf_counter() - t_dec

            wav = io.BytesIO()
            soundfile.write(wav, audio, self.SAMPLE_RATE, format="WAV", subtype="PCM_16")
            total_s = time.perf_counter() - t0
            dur_s = len(audio) / float(self.SAMPLE_RATE)

            self._req_count += 1

            stats = {
                "frames": target_frames,
                "decoded_frames": keep_frames,
                "audio_s": round(dur_s, 2),
                "sample_s": round(samp_s, 2),
                "decode_s": round(dec_s, 2),
                "total_s": round(total_s, 2),
                "rtf": round(total_s / max(dur_s, 0.01), 2),
                "steps": num_steps,
                "rss_mb": round(_rss_mb()),
            }
            return wav.getvalue(), stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--irodori-repo", default=os.path.expanduser("~/irodori-v5/Irodori-TTS"))
    parser.add_argument("--voice", default=os.path.expanduser("~/irodori-v5/tofu-v5.speaker.safetensors"))
    parser.add_argument("--dacvae-onnx", default=os.path.expanduser("~/irodori-v5/dacvae_decoder.onnx"))
    parser.add_argument("--checkpoint", default="Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--schedule", default="sway")
    parser.add_argument("--sway-coeff", type=float, default=-0.8)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    engine = IrodoriV5CPUEngine(
        irodori_repo=args.irodori_repo,
        checkpoint=args.checkpoint,
        voice_embed_path=args.voice,
        dacvae_onnx_path=args.dacvae_onnx,
        threads=args.threads,
        default_steps=args.steps,
        default_schedule=args.schedule,
        default_sway_coeff=args.sway_coeff,
    )

    if not args.no_warmup:
        _, ws = engine.synthesize({"input": "こんにちは。", "steps": 4, "seed": 1})
        print(f"[irodori-v5] warmup done: {ws}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, kind: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = json.dumps(
                    {
                        "status": "ok",
                        "model": "irodori-tts-v5-small-cpu-int8",
                        "default_steps": args.steps,
                        "rss_mb": round(_rss_mb()),
                    }
                ).encode("utf-8")
                return self._reply(200, "application/json", payload)
            self._reply(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            if self.path != "/v1/audio/speech":
                return self._reply(404, "text/plain", b"not found")
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 256 * 1024:
                    return self._reply(413, "text/plain", b"payload too large")
                body = json.loads(self.rfile.read(length))
                wav_bytes, stats = engine.synthesize(body)
                # 長文の中間テンソル (数 GB) は synthesize から戻った時点で解放済み。それを毎回 OS に返し、
                # 8GB / Swap なしの VM で常駐 RSS が最大値のまま残らないようにする
                gc.collect()
                _malloc_trim()
                stats["rss_after_mb"] = round(_rss_mb())
                print(
                    f"[synth] steps={stats['steps']} audio={stats['audio_s']}s "
                    f"total={stats['total_s']}s (RTF={stats['rtf']}x, "
                    f"samp={stats['sample_s']}s, dec={stats['decode_s']}s, "
                    f"frames={stats['decoded_frames']}/{stats['frames']}) "
                    f"RSS={stats['rss_mb']}MB -> {stats['rss_after_mb']}MB",
                    flush=True,
                )
                self._reply(200, "audio/wav", wav_bytes)
            except ValueError as err:
                self._reply(400, "text/plain; charset=utf-8", str(err).encode("utf-8"))
            except Exception as err:
                self.log_error("synthesis failed: %r", err)
                self._reply(500, "text/plain; charset=utf-8", str(err).encode("utf-8"))

        def log_message(self, *_: Any) -> None:
            pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Ready at http://{args.host}:{args.port}/ (Irodori-TTS v5 Small CPU)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
