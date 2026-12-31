# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""GLM-5.3 Flash (``code_path = 'glm5n'``) streaming adapter: 4-stream hyper-connections, NoPE,
and layer-45 MTP drafting layer on top of ``DecoderArch``."""
from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import fill_module
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family


def _cache_kwarg_name(fn) -> str:
    """Return ``'cache'`` on transformers >= 5.26 when ``past_key_values`` was renamed, else ``'past_key_values'``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    return "cache" if ("cache" in params and "past_key_values" not in params) else "past_key_values"


def _call_mask_fn(fn, *, config, inputs_embeds: torch.Tensor):
    """Call a transformers mask helper across both ``past_key_values`` (<=5.25) and ``cache`` (>=5.26)."""
    kw: dict = {"config": config, "inputs_embeds": inputs_embeds, "attention_mask": None}
    kw[_cache_kwarg_name(fn)] = None
    return fn(**kw)


class DraftLayer(nn.Module):
    """Drafting layer as stored: ``eh_proj``, ``enorm``, ``hnorm``, ``shared_head.norm`` and one
    sparse-attention decoder layer without hyper-connections."""

    def __init__(self, M, tc, l: int, moe: bool):
        super().__init__()
        D, eps = tc.hidden_size, tc.rms_norm_eps
        self.eh_proj = nn.Linear(2 * D, D, bias=False)
        self.enorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.hnorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.shared_head = nn.Module()
        self.shared_head.norm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.input_layernorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.post_attention_layernorm = M.Glm5NextTextRMSNorm(D, eps=eps)
        self.self_attn = M.Glm5NextTextAttention(tc, l)
        self.mlp = M.Glm5NextTextMoE(tc) if moe else M.Glm5NextTextMLP(tc)

    def forward(self, emb: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.eh_proj(torch.cat([self.enorm(emb), self.hnorm(h)], dim=-1))
        cache_kw = {_cache_kwarg_name(self.self_attn.forward): None}
        a, _, top = self.self_attn(
            hidden_states=self.input_layernorm(x), attention_mask=mask,
            prev_topk_indices=None, **cache_kw,
        )
        if top is not None:
            raise RuntimeError("drafting layer: its attention handed on a top-k (a 'shared' indexer after it)")
        y = x + a
        z = y + self.mlp(self.post_attention_layernorm(y))
        return self.shared_head.norm(z)


def _make_mem_safe_chunk_kda(l2norm_fn):
    """Memory-bounded exact PyTorch ``chunk_kimi_delta_attention`` for non-CUDA/XPU devices lacking FLA.

    Replaces transformers' 6-D ``[B, H, NC, C, C, D]`` broadcast (4 GiB/row forward, >16 GiB backward) with
    head-blocked + chunk-streamed + autograd-checkpointed execution (<3.5 GiB peak at B=4, S=2048, H=64, D=128)
    and exact ``solve_triangular`` inversion (fwd max_diff < 5e-7, bwd rel_diff < 1e-5 vs transformers).
    """

    def _chunk_kda_mem_safe(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        initial_dtype = query.dtype
        q_all, k_all, v_all, b_all, g_all = [
            x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
        ]
        if use_qk_l2norm_in_kernel:
            q_all = l2norm_fn(q_all, dim=-1, eps=1e-6)
            k_all = l2norm_fn(k_all, dim=-1, eps=1e-6)
        B, H, S, Dk = k_all.shape
        Dv = v_all.shape[-1]
        scale = 1.0 / (q_all.shape[-1] ** 0.5)
        pad = (chunk_size - S % chunk_size) % chunk_size
        T = S + pad
        NC = T // chunk_size
        if pad:
            q_all = F.pad(q_all, (0, 0, 0, pad)) * scale
            k_all = F.pad(k_all, (0, 0, 0, pad))
            v_all = F.pad(v_all, (0, 0, 0, pad))
            g_all = F.pad(g_all, (0, 0, 0, pad))
            b_all = F.pad(b_all, (0, pad))
        else:
            q_all = q_all * scale

        mask0 = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q_all.device), diagonal=0)
        mask1 = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q_all.device), diagonal=1)
        eye = torch.eye(chunk_size, dtype=torch.float32, device=q_all.device)

        def _run_block(qb, kb, vb, gb, bb, st0):
            bh_b, bh_h = qb.shape[0], qb.shape[1]
            v_beta = vb * bb.unsqueeze(-1)
            k_beta = kb * bb.unsqueeze(-1)
            q_c, k_c, v_c, g_c, kb_c, vb_c = [
                x.reshape(bh_b, bh_h, NC, chunk_size, x.shape[-1]) for x in (qb, kb, vb, gb, k_beta, v_beta)
            ]
            g_c = g_c.cumsum(dim=-2)

            attn_list = []
            intra_list = []
            for i in range(NC):
                gi = g_c[:, :, i]
                dm = (gi.unsqueeze(-2) - gi.unsqueeze(-3)).masked_fill(mask1[..., None], float("-inf")).exp()
                a_i = -(kb_c[:, :, i].unsqueeze(-2) * k_c[:, :, i].unsqueeze(-3) * dm).sum(dim=-1).masked_fill(mask0, 0.0)
                in_i = (q_c[:, :, i].unsqueeze(-2) * k_c[:, :, i].unsqueeze(-3) * dm).sum(dim=-1).masked_fill(mask1, 0.0)
                attn_list.append(a_i)
                intra_list.append(in_i)
            attn = torch.stack(attn_list, dim=2)
            attn_intra = torch.stack(intra_list, dim=2)
            lhs = eye - attn
            inv = torch.linalg.solve_triangular(lhs, eye.expand_as(lhs), upper=False, unitriangular=True)
            val_c = inv @ vb_c
            k_cum = inv @ (kb_c * g_c.exp())

            state = (
                torch.zeros(bh_b, bh_h, Dk, Dv, dtype=torch.float32, device=qb.device)
                if st0 is None
                else st0.to(torch.float32)
            )
            outs = []
            for i in range(NC):
                qi = q_c[:, :, i]
                ki = k_c[:, :, i]
                vi = val_c[:, :, i]
                gi = g_c[:, :, i]
                inter = (qi * gi.exp()) @ state
                v_new = vi - k_cum[:, :, i] @ state
                outs.append(inter + attn_intra[:, :, i] @ v_new)
                state = (
                    state * gi[:, :, -1].exp().unsqueeze(-1)
                    + (ki * (gi[:, :, -1:] - gi).exp()).transpose(-1, -2) @ v_new
                )
            out = torch.stack(outs, dim=2).reshape(bh_b, bh_h, T, Dv)[:, :, :S]
            return out, state

        use_ckpt = torch.is_grad_enabled() and any(t.requires_grad for t in (q_all, k_all, v_all, g_all, b_all))
        h_blk = (4 if B <= 2 else 2) if use_ckpt else (8 if B <= 2 else 4)
        out_heads = []
        st_heads = []
        for h0 in range(0, H, h_blk):
            h1 = min(H, h0 + h_blk)
            st0 = None if initial_state is None else initial_state[:, h0:h1]
            if use_ckpt:
                oh, sh = torch.utils.checkpoint.checkpoint(
                    _run_block,
                    q_all[:, h0:h1],
                    k_all[:, h0:h1],
                    v_all[:, h0:h1],
                    g_all[:, h0:h1],
                    b_all[:, h0:h1],
                    st0,
                    use_reentrant=False,
                )
            else:
                oh, sh = _run_block(q_all[:, h0:h1], k_all[:, h0:h1], v_all[:, h0:h1], g_all[:, h0:h1], b_all[:, h0:h1], st0)
            out_heads.append(oh)
            if output_final_state:
                st_heads.append(sh)
        out = torch.cat(out_heads, dim=1).transpose(1, 2).contiguous().to(initial_dtype)
        final_st = torch.cat(st_heads, dim=1) if output_final_state else None
        return out, final_st

    return _chunk_kda_mem_safe


@register_family("glm5n")
class Glm5NextArch(DecoderArch):
    """GLM-5.3 Flash text model (+ layer-45 drafting layer), one decoder layer at a time."""

    CODE_PATH = "glm5n"

    def _resolve_classes(self) -> None:
        c = self.st.arch["classes"]
        self.Layer = getattr(self.M, c["layer"])
        self.Norm = getattr(self.M, c["norm"])
        self.Rot = None
        if torch.device(self.dev).type == "xpu" and hasattr(self.M, "chunk_kimi_delta_attention") and hasattr(self.M, "l2norm"):
            if not getattr(self.M, "_fitq_kda_mem_safe", False):
                self.M.chunk_kimi_delta_attention = _make_mem_safe_chunk_kda(self.M.l2norm)
                self.M._fitq_kda_mem_safe = True

    def _configure_text_config(self) -> None:
        super()._configure_text_config()
        shared = [i for i, t in enumerate(self.tc.indexer_types) if t != "full"]
        if shared:
            raise ValueError(
                f"{self.path}: indexer_types not 'full' at layers {shared}: a shared top-k is carried from "
                f"layer to layer, which a layer-at-a-time conversion does not do"
            )

    def _resolve_head_name(self) -> str:
        if self.tied or not self.ck.has(self.st.head_name):
            raise ValueError(f"glm5_next: the converter expects an untied {self.st.head_name}")
        return self.st.head_name

    def _init_carry(self) -> None:
        self.mtp_at = int(self.tc.num_hidden_layers)
        self._trim_info = self._read_trim()
        self.n_layers = self._trim_info["layers"] if self._trim_info else self.mtp_at
        self.hc = int(self.tc.hc_mult)
        self.W = self.hc * self.D

    @property
    def trim(self) -> dict | None:
        return self._trim_info

    def _read_trim(self) -> dict | None:
        p = self.path / "TRIM.json"
        if not p.exists():
            return None
        raw = p.read_bytes()
        t = json.loads(raw)
        n, of = t.get("layers"), self.mtp_at
        if not isinstance(n, int) or not 1 <= n < of:
            raise ValueError(f"{p}: layers {n!r} must be an int in 1..{of - 1} (config num_hidden_layers {of})")
        if t.get("mtp") and t.get("mtp_layer") != of:
            raise ValueError(f"{p}: mtp_layer {t.get('mtp_layer')!r} != config num_hidden_layers {of}")
        have = [l for l in range(of + 1) if self.ck.names(self.layer_prefix(l))]
        want = list(range(n)) + ([of] if t.get("mtp") else [])
        if have != want:
            raise ValueError(
                f"{p}: the checkpoint's layers {have} are not the cut's {want} (layers 0..{n - 1}"
                f"{' + drafting layer ' + str(of) if t.get('mtp') else ''})"
            )
        return dict(
            layers=n, of=of, mtp=bool(t.get("mtp")), what="engine-check cut: NOT the model",
            trim_sha256=hashlib.sha256(raw).hexdigest(),
        )

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W)
        if self.trim:
            d["trim"] = self.trim
        return d

    def _fill(
        self,
        mod: nn.Module,
        raw: dict,
        where: str,
        layer_idx: int = -1,
        *,
        pre_filled: set[str] | None = None,
        plan_offload: bool = True,
    ) -> nn.Module:
        mod, offload_names, chunk_size = fill_module(
            self, mod, raw, where, pre_filled=pre_filled, plan_offload=plan_offload
        )
        self._bind_experts(mod, layer_idx, offload_names, chunk_size)
        return mod

    def prepopulate_shared_experts(self, l: int, store, *, compute_device: str = "cpu") -> bool:
        """Stream per-expert BF16 checkpoint tensors directly into ``SharedExpertStore`` (zero private stacking buffer)."""
        if store is None:
            return False
        tag = f"L{int(l):03d}"
        if store.has_layer(tag):
            return True
        ex_cfg = (self.st.arch.get("experts") or {}) if self.st is not None else {}
        ex_mod = ex_cfg.get("module")
        if not ex_mod or ex_cfg.get("layout") != "per_expert_checkpoint":
            return False
        p = self.layer_prefix(l)
        rx = re.compile("^" + re.escape(ex_mod) + r"\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
        keys: dict[str, dict[int, str]] = {}
        for k in self.layer_names(l):
            m = rx.match(k[len(p) :])
            if m is None:
                continue
            if self.ck.blockfp(k) is not None:
                return False
            keys.setdefault(m.group(2), {})[int(m.group(1))] = k
        if not {"gate_proj", "up_proj", "down_proj"}.issubset(keys):
            return False
        E = len(keys["down_proj"])
        if E <= 0 or any(sorted(d) != list(range(E)) for d in keys.values()):
            return False

        from concurrent.futures import ThreadPoolExecutor
        import os as _os
        from fitq.convert.shared_experts import SharedTensorSpec

        I, D = int(self.tc.moe_intermediate_size), int(self.D)
        gu_name, dn_name = f"{ex_mod}.gate_up_proj", f"{ex_mod}.down_proj"
        specs = [
            SharedTensorSpec(gu_name, (E, 2 * I, D), self.dtype),
            SharedTensorSpec(dn_name, (E, D, I), self.dtype),
        ]
        n_workers = max(1, min(8, (_os.cpu_count() or 2) // 4, E))

        def _populate_cpu(dst: dict[str, torch.Tensor]) -> None:
            gu_dst, dn_dst = dst[gu_name], dst[dn_name]

            def _do_expert(e: int) -> None:
                g = self.ck.get(keys["gate_proj"][e])
                u = self.ck.get(keys["up_proj"][e])
                d = self.ck.get(keys["down_proj"][e])
                gu_dst[e, :I].copy_(g)
                gu_dst[e, I:].copy_(u)
                dn_dst[e].copy_(d)
                del g, u, d

            if n_workers <= 1:
                for e in range(E):
                    _do_expert(e)
            else:
                with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="fitq-glm5n-shx") as pool:
                    list(pool.map(_do_expert, range(E)))

        store.get_or_create(tag, specs, _populate_cpu)
        return bool(store.has_layer(tag))

    def build_layer(
        self,
        l: int,
        raw: dict | None = None,
        *,
        skip_routed_experts: bool = False,
        skip_names: set[str] | frozenset[str] | None = None,
        skip_params: set[str] | frozenset[str] | None = None,
    ) -> nn.Module:
        if skip_params:
            return super().build_layer(
                l, raw, skip_routed_experts=skip_routed_experts, skip_names=skip_names, skip_params=skip_params
            )
        raw = self.read_layer(l, self.read_pool, skip_routed_experts=skip_routed_experts) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        pre_filled = set(self.expert_tensor_names("")) if skip_routed_experts else None
        return self._fill(
            layer, raw, f"layer {l}", layer_idx=l, pre_filled=pre_filled, plan_offload=(not skip_routed_experts)
        )

    def _uses_compression_mask(self) -> bool:
        """True on transformers >= 5.26.0 where ``glm5_next`` indexed_attention expects cumulative count masks."""
        return hasattr(self.M, "create_compression_mask") or hasattr(self.M, "prepare_compression_groups")

    def _resolve_compression_mask_fn(self):
        fn = getattr(self.M, "create_compression_mask", None)
        if fn is not None:
            return fn
        try:
            return getattr(importlib.import_module("transformers.masking_utils"), "create_compression_mask", None)
        except ImportError:
            return None

    def _build_mask_for_type(self, layer_type: str, fn_name: str, B: int, S: int, x: torch.Tensor) -> torch.Tensor:
        if layer_type == "indexed_attention" and self._uses_compression_mask():
            fn = self._resolve_compression_mask_fn()
            if fn is not None:
                m = _call_mask_fn(fn, config=self.tc, inputs_embeds=x)
                if m is not None:
                    return m
            # Right-aligned cumulative valid-token counts [0, 1, ..., S] for unpadded sequences (transformers >= 5.26).
            return torch.arange(0, S + 1, dtype=torch.long, device=self.dev).unsqueeze(0).expand(B, -1).contiguous()
        fn = getattr(self.M, fn_name)
        m = _call_mask_fn(fn, config=self.tc, inputs_embeds=x)
        return (torch.ones(B, S, dtype=torch.bool, device=self.dev) if m is None else m).bool()

    def layer_kwargs(self, B: int, S: int) -> dict:
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            cache_key = _cache_kwarg_name(self.Layer.forward)
            kw = {}
            for t, fn in self.st.arch["layer_types"].items():
                m = self._build_mask_for_type(t, fn, B, S, x)
                kw[t] = dict(
                    attention_mask=m, position_ids=pos, position_embeddings=None,
                    prev_topk_indices=None, **{cache_key: None},
                )
            self._kw = {key: kw}
        return self._kw[key]

    def run_layer(self, layer: nn.Module, l: int, x: torch.Tensor,
                  ids: torch.Tensor | None = None, app: int | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        y, top = layer(x.view(B, S, self.hc, self.D), **self.layer_kwargs_for(l, B, S))
        if top is not None:
            raise RuntimeError(f"layer {l} handed on a top-k (a 'shared' indexer layer follows): not supported")
        return y.reshape(B, S, self.W)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w).repeat(1, 1, self.hc)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dev)
        return self.norm(x.view(*x.shape[:-1], self.hc, self.D).mean(dim=-2))

    def mtp_layer(self, m) -> nn.Module:
        return m

    @property
    def mtp_records(self) -> tuple[int, str]:
        return self.mtp_at, ""

    def build_mtp(self) -> nn.Module:
        pre = self.check_mtp()
        L = self.mtp_at
        if pre != self.layer_prefix(L):
            raise ValueError(
                f"drafting prefix {pre!r}: GLM-5.3 Flash keeps it at layer num_hidden_layers ({self.layer_prefix(L)!r})"
            )
        raw = self.read_layer(L, self.read_pool)
        tc_m = copy.deepcopy(self.tc)
        tc_m.num_hidden_layers = L + 1
        tc_m.layer_types = list(self.tc.layer_types) + ["indexed_attention"]
        tc_m.mlp_layer_types = list(self.tc.mlp_layer_types) + ["sparse"]
        tc_m.indexer_types = list(self.tc.indexer_types) + ["full"]
        moe = (
            any(k.startswith(self.st.experts_module + ".") for k in raw)
            or any(k.startswith(self.st.experts_module + ".") for k in (raw.get("_shared_experts") or ()))
        )
        with torch.device("meta"):
            m = DraftLayer(self.M, tc_m, L, moe)
        return self._fill(m, raw, "drafting layer", layer_idx=L)

    def run_mtp(self, m, h_final: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(ids[:, 1:].to(self.dev), self.embed_w)
        h = h_final[:, :-1].to(self.dev)
        B, S = h.shape[0], h.shape[1]
        fn_name = self.st.arch["layer_types"].get("indexed_attention", "create_recurrent_attention_mask")
        mask = self._build_mask_for_type("indexed_attention", fn_name, B, S, h)
        return m(emb, h, mask)
