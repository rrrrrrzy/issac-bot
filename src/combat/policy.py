"""Factored-head (move 9 x shoot 5) recurrent Entity-Attention combat RL policy.

Supports:
  - arch_version="v1": legacy compact CNN + Cross-Attention + GRU (1.1M params, backwards-compatible with v2..v5 ckpts)
  - arch_version="v2": IMPALA ResNet CNN (+ CoordConv) + 2-layer Entity Self-Attention Transformer +
    8-query Cross-Attention + ResNet 7x7 local CNN + 512-dim LSTM (~5.9M params)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_ANIM_BUCKETS,
    ENTITY_KIND_BUCKETS,
    ENTITY_NUM_DIM,
    ENTITY_TYPE_BUCKETS,
    ENTITY_VARIANT_BUCKETS,
    GOAL_DIM,
    PLAYER_DIM,
    PREV_ACTION_DIM,
)

MOVE_CLASSES = 9
SHOOT_CLASSES = 5
LOCAL_CROP_RADIUS = 3  # 7x7 un-downsampled player-centered crop (exact 1-cell rock/fire resolution)
LOCAL_CROP_SIZE = 2 * LOCAL_CROP_RADIUS + 1  # 7


class _ResBlock(nn.Module):
    """IMPALA-style residual conv block preserving spatial resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


@dataclass(frozen=True)
class PolicyConfig:
    hidden_dim: int = 256
    entity_dim: int = 96
    n_queries: int = 8
    n_attn_heads: int = 4
    n_entity_layers: int = 0
    use_gru: bool = True
    rnn_type: str = "gru"  # "gru" | "lstm"
    arch_version: str = "v1"  # "v1" (legacy compact) | "v2" (IMPALA + Transformer + LSTM)
    use_aux_nav: bool = False
    use_anim_emb: bool = False
    use_local_crop: bool = True
    player_dim: int = PLAYER_DIM
    canvas_channels: int = CANVAS_CHANNELS
    entity_num_dim: int = ENTITY_NUM_DIM

    def to_dict(self) -> dict[str, int | bool | str]:
        out: dict[str, int | bool | str] = {
            "hidden_dim": self.hidden_dim,
            "entity_dim": self.entity_dim,
            "n_queries": self.n_queries,
            "n_attn_heads": self.n_attn_heads,
            "n_entity_layers": self.n_entity_layers,
            "use_gru": self.use_gru,
            "rnn_type": self.rnn_type,
            "arch_version": self.arch_version,
            "use_anim_emb": self.use_anim_emb,
            "use_local_crop": self.use_local_crop,
            "player_dim": self.player_dim,
            "canvas_channels": self.canvas_channels,
            "entity_num_dim": self.entity_num_dim,
        }
        if self.use_aux_nav:
            out["use_aux_nav"] = True
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "PolicyConfig":
        # Backwards-compatible defaults for legacy M3 v2/v3/v4, v5, and v6 checkpoints
        is_legacy_v4 = "use_local_crop" not in raw and "canvas_channels" not in raw
        is_legacy_v5 = (not is_legacy_v4) and ("player_dim" not in raw)
        arch = str(raw.get("arch_version", "v1"))
        return cls(
            hidden_dim=int(raw.get("hidden_dim", 512 if arch == "v2" else 256)),
            entity_dim=int(raw.get("entity_dim", 160 if arch == "v2" else 96)),
            n_queries=int(raw.get("n_queries", 4 if (is_legacy_v4 or is_legacy_v5) else 8)),
            n_attn_heads=int(raw.get("n_attn_heads", 8 if arch == "v2" else 4)),
            n_entity_layers=int(raw.get("n_entity_layers", 2 if arch == "v2" else 0)),
            use_gru=bool(raw.get("use_gru", True)),
            rnn_type=str(raw.get("rnn_type", "lstm" if arch == "v2" else "gru")),
            arch_version=arch,
            use_aux_nav=bool(raw.get("use_aux_nav", False)),
            use_anim_emb=bool(raw.get("use_anim_emb", True if is_legacy_v4 else False)),
            use_local_crop=bool(raw.get("use_local_crop", False if is_legacy_v4 else True)),
            player_dim=int(raw.get("player_dim", 24 if (is_legacy_v4 or is_legacy_v5) else PLAYER_DIM)),
            canvas_channels=int(raw.get("canvas_channels", 10 if is_legacy_v4 else CANVAS_CHANNELS)),
            entity_num_dim=int(
                raw.get("entity_num_dim", 28 if is_legacy_v4 else (30 if is_legacy_v5 else ENTITY_NUM_DIM))
            ),
        )


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class CombatPolicy(nn.Module):
    """L1 combat Actor-Critic with Entity Transformer/Cross-Attention, full-room 16x28 CNN,
    7x7 local CNN, GRU/LSTM temporal core, factored move(9) + shoot(5) heads, and aux heads."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        d = self.config.hidden_dim
        ed = self.config.entity_dim
        nq = self.config.n_queries
        is_v2 = self.config.arch_version == "v2"
        p_feat_dim = 192 if is_v2 else 128

        # Player + previous action + goal encoder
        p_dim = self.config.player_dim
        self.player_enc = nn.Sequential(
            nn.Linear(p_dim + PREV_ACTION_DIM + GOAL_DIM, p_feat_dim),
            nn.LayerNorm(p_feat_dim),
            nn.GELU(),
            nn.Linear(p_feat_dim, p_feat_dim),
            nn.LayerNorm(p_feat_dim),
            nn.GELU(),
        )

        # Entity token encoder + optional relational self-attention + player-conditioned cross-attention
        c_ch = self.config.canvas_channels
        e_num_dim = self.config.entity_num_dim
        t_emb_dim = 32 if is_v2 else 24
        v_emb_dim = 16 if is_v2 else 12
        k_emb_dim = 8
        self.type_emb = nn.Embedding(ENTITY_TYPE_BUCKETS, t_emb_dim)
        self.variant_emb = nn.Embedding(ENTITY_VARIANT_BUCKETS, v_emb_dim)
        self.kind_emb = nn.Embedding(ENTITY_KIND_BUCKETS, k_emb_dim)
        self.anim_emb = nn.Embedding(ENTITY_ANIM_BUCKETS, 12) if self.config.use_anim_emb else None
        ent_in_dim = e_num_dim + t_emb_dim + v_emb_dim + k_emb_dim + (12 if self.config.use_anim_emb else 0)
        self.entity_enc = nn.Sequential(
            nn.Linear(ent_in_dim, ed),
            nn.LayerNorm(ed),
            nn.GELU(),
            nn.Linear(ed, ed),
            nn.LayerNorm(ed),
        )
        self.queries = nn.Parameter(torch.randn(nq, ed) * 0.02)
        self.player_to_query = nn.Linear(p_feat_dim, ed)
        self.null_entity = nn.Parameter(torch.zeros(1, 1, ed))

        if self.config.n_entity_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=ed,
                nhead=self.config.n_attn_heads,
                dim_feedforward=ed * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.entity_transformer: nn.Module | None = nn.TransformerEncoder(
                enc_layer,
                num_layers=self.config.n_entity_layers,
                enable_nested_tensor=False,
            )
        else:
            self.entity_transformer = None

        self.entity_attn = nn.MultiheadAttention(
            embed_dim=ed,
            num_heads=self.config.n_attn_heads,
            dropout=0.0,
            batch_first=True,
        )

        # Full-room 16x28 spatial canvas CNN
        if is_v2:
            # CoordConv (x, y in [-1, 1]) + 3-stage IMPALA residual pyramid
            xs = torch.linspace(-1.0, 1.0, CANVAS_W, dtype=torch.float32).view(1, 1, 1, CANVAS_W).expand(1, 1, CANVAS_H, CANVAS_W)
            ys = torch.linspace(-1.0, 1.0, CANVAS_H, dtype=torch.float32).view(1, 1, CANVAS_H, 1).expand(1, 1, CANVAS_H, CANVAS_W)
            self.register_buffer("_coord_grid", torch.cat([xs, ys], dim=1), persistent=False)
            c_feat_dim = 256
            self.canvas_cnn = nn.Sequential(
                nn.Conv2d(c_ch + 2, 48, kernel_size=3, padding=1),         # 16x28 -> 16x28
                _ResBlock(48),
                nn.GELU(),
                nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),     # 16x28 -> 8x14
                _ResBlock(96),
                nn.GELU(),
                nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),    # 8x14  -> 4x7
                _ResBlock(128),
                nn.GELU(),
                nn.Flatten(),
                nn.Linear(128 * 4 * 7, c_feat_dim),
                nn.LayerNorm(c_feat_dim),
                nn.GELU(),
            )
        else:
            c_feat_dim = 128
            self.canvas_cnn = nn.Sequential(
                nn.Conv2d(c_ch, 32, kernel_size=3, padding=1),             # 16x28 -> 16x28
                nn.GELU(),
                nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),     # 16x28 -> 8x14
                nn.GELU(),
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),     # 8x14  -> 4x7
                nn.GELU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),               # 4x7   -> 4x7
                nn.GELU(),
                nn.Flatten(),
                nn.Linear(64 * 4 * 7, c_feat_dim),
                nn.LayerNorm(c_feat_dim),
                nn.GELU(),
            )

        # Un-downsampled player-centered 7x7 high-resolution local CNN (exact 1-cell rock/fire/LOS awareness)
        if self.config.use_local_crop:
            if is_v2:
                local_feat_dim = 128
                self.local_cnn: nn.Module | None = nn.Sequential(
                    nn.Conv2d(c_ch, 48, kernel_size=3, padding=1),         # 7x7 -> 7x7
                    _ResBlock(48),
                    nn.GELU(),
                    nn.Conv2d(48, 64, kernel_size=3, padding=0),           # 7x7 -> 5x5
                    nn.GELU(),
                    nn.Conv2d(64, 64, kernel_size=3, padding=0),           # 5x5 -> 3x3
                    nn.GELU(),
                    nn.Flatten(),
                    nn.Linear(64 * 3 * 3, local_feat_dim),
                    nn.LayerNorm(local_feat_dim),
                    nn.GELU(),
                )
            else:
                local_feat_dim = 64
                self.local_cnn = nn.Sequential(
                    nn.Conv2d(c_ch, 32, kernel_size=3, padding=1),         # 7x7 -> 7x7
                    nn.GELU(),
                    nn.Conv2d(32, 32, kernel_size=3, padding=0),           # 7x7 -> 5x5
                    nn.GELU(),
                    nn.Conv2d(32, 32, kernel_size=3, padding=0),           # 5x5 -> 3x3
                    nn.GELU(),
                    nn.Flatten(),
                    nn.Linear(32 * 3 * 3, local_feat_dim),
                    nn.LayerNorm(local_feat_dim),
                    nn.GELU(),
                )
            self.register_buffer("_crop_offs", torch.arange(LOCAL_CROP_SIZE, dtype=torch.long), persistent=False)
        else:
            local_feat_dim = 0
            self.local_cnn = None

        # Fusion -> temporal GRU/LSTM -> Actor / Critic / Aux heads
        fused_in = p_feat_dim + nq * ed + c_feat_dim + local_feat_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        if self.config.use_gru and self.config.rnn_type == "lstm":
            self.lstm: nn.LSTM | None = nn.LSTM(d, d, num_layers=1, batch_first=True)
            self.gru: nn.GRU | None = None
            self.hidden_slots: int = 2
        elif self.config.use_gru:
            self.lstm = None
            self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
            self.hidden_slots = 1
        else:
            self.lstm = None
            self.gru = None
            self.hidden_slots = 1
        self.post_norm = nn.LayerNorm(d)

        if is_v2:
            self.actor_mlp = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
            self.critic_mlp = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        else:
            self.actor_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())
            self.critic_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())

        self.move_head = nn.Linear(d, MOVE_CLASSES)
        self.shoot_head = nn.Linear(d, SHOOT_CLASSES)
        self.aux_aim_head = nn.Linear(d, SHOOT_CLASSES)
        self.aux_nav_head = nn.Linear(d, MOVE_CLASSES) if self.config.use_aux_nav else None
        self.value_head = nn.Linear(d, 1)

        # Orthogonal init for stable PPO updates + positive LSTM forget-gate bias
        self.apply(lambda m: _ortho_init(m, gain=1.0))
        if self.lstm is not None:
            with torch.no_grad():
                for name, param in self.lstm.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif "bias" in name:
                        param.zero_()
                        param[d : 2 * d].fill_(1.0)  # PyTorch LSTM gate order: i, f, g, o
        _ortho_init(self.move_head, gain=0.01)
        _ortho_init(self.shoot_head, gain=0.01)
        _ortho_init(self.aux_aim_head, gain=0.1)
        if self.aux_nav_head is not None:
            _ortho_init(self.aux_nav_head, gain=0.1)
        _ortho_init(self.value_head, gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            (self.hidden_slots, batch_size, self.config.hidden_dim),
            dtype=torch.float32,
            device=device,
        )

    def _extract_local_crop(self, canvas: torch.Tensor) -> torch.Tensor:
        """Extract exact un-downsampled 7x7 player-centered patch from full-room (N, C, H, W) canvas."""
        n, _c, _h, w = canvas.shape
        r = LOCAL_CROP_RADIUS
        player_plane = canvas[:, 8]  # (N, H, W)
        flat_idx = player_plane.reshape(n, -1).argmax(dim=-1)
        has_player = (player_plane.reshape(n, -1).sum(dim=-1) > 0.5).to(canvas.dtype).view(n, 1, 1, 1)
        pr = torch.div(flat_idx, w, rounding_mode="floor")
        pc = flat_idx % w

        padded = F.pad(canvas, (r, r, r, r), mode="constant", value=0.0)
        offs = self._crop_offs  # (7,)
        rows = pr[:, None, None] + offs[None, :, None]       # (N, 7, 1)
        cols = pc[:, None, None] + offs[None, None, :]       # (N, 1, 7)
        b_idx = torch.arange(n, device=canvas.device)[:, None, None]
        crop = padded[b_idx, :, rows, cols].permute(0, 3, 1, 2).contiguous()  # (N, C, 7, 7)
        return crop * has_player

    def encode_frame(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Encode flat batch of frames (N, ...) -> (N, hidden_dim)."""
        player_vec = obs["player"][..., : self.config.player_dim]
        player_in = torch.cat([player_vec, obs["prev_action"], obs["goal"]], dim=-1)
        p_feat = self.player_enc(player_in)

        ent_num = obs["entities"][..., : self.config.entity_num_dim]
        e_parts = [
            ent_num,
            self.type_emb(obs["entity_type"]),
            self.variant_emb(obs["entity_variant"]),
            self.kind_emb(obs["entity_kind"]),
        ]
        if self.anim_emb is not None:
            e_parts.append(self.anim_emb(obs["entity_anim"]))
        e_tok = self.entity_enc(torch.cat(e_parts, dim=-1))  # (N, M, ed)
        n = e_tok.shape[0]
        # Prepend learned null token so self/cross attention is always well-defined even with 0 entities
        null_tok = self.null_entity.expand(n, 1, -1)
        kv = torch.cat([null_tok, e_tok], dim=1)  # (N, M+1, ed)
        null_valid = torch.zeros((n, 1), dtype=torch.bool, device=kv.device)
        key_pad = torch.cat([null_valid, ~obs["entity_mask"].bool()], dim=1)

        if self.entity_transformer is not None:
            kv = self.entity_transformer(kv, src_key_padding_mask=key_pad)

        q = self.queries.unsqueeze(0) + self.player_to_query(p_feat).unsqueeze(1)  # (N, nq, ed)
        e_summary, _ = self.entity_attn(q, kv, kv, key_padding_mask=key_pad, need_weights=False)

        canvas_in = obs["canvas"][:, : self.config.canvas_channels]
        if self.config.arch_version == "v2":
            coords = self._coord_grid.expand(n, -1, -1, -1).to(dtype=canvas_in.dtype)
            c_feat = self.canvas_cnn(torch.cat([canvas_in, coords], dim=1))
        else:
            c_feat = self.canvas_cnn(canvas_in)
        fuse_parts = [p_feat, e_summary.flatten(1), c_feat]
        if self.local_cnn is not None:
            fuse_parts.append(self.local_cnn(self._extract_local_crop(canvas_in)))
        fused = self.fusion(torch.cat(fuse_parts, dim=-1))
        return fused

    def _run_rnn_step(
        self,
        feat: torch.Tensor,
        hidden: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_hidden(feat.shape[0], feat.device)
        if self.lstm is not None:
            h_in = hidden[0:1].contiguous()
            c_in = hidden[1:2].contiguous()
            out, (h_out, c_out) = self.lstm(feat.unsqueeze(1), (h_in, c_in))
            return self.post_norm(out.squeeze(1)), torch.cat([h_out, c_out], dim=0)
        if self.gru is not None:
            out, next_hidden = self.gru(feat.unsqueeze(1), hidden)
            return self.post_norm(out.squeeze(1)), next_hidden
        return self.post_norm(feat), hidden

    def _run_rnn_sequence(
        self,
        feats: torch.Tensor,
        dones_seq: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> torch.Tensor:
        b, t = feats.shape[:2]
        if self.lstm is not None:
            h = init_hidden[0:1].contiguous()
            c = init_hidden[1:2].contiguous()
            outputs = []
            for step in range(t):
                keep = (1.0 - dones_seq[:, step]).view(1, b, 1)
                h = h * keep
                c = c * keep
                out_t, (h, c) = self.lstm(feats[:, step : step + 1, :], (h, c))
                outputs.append(out_t)
            return self.post_norm(torch.cat(outputs, dim=1))
        if self.gru is not None:
            h = init_hidden
            outputs = []
            for step in range(t):
                keep = (1.0 - dones_seq[:, step]).view(1, b, 1)
                h = h * keep
                out_t, h = self.gru(feats[:, step : step + 1, :], h)
                outputs.append(out_t)
            return self.post_norm(torch.cat(outputs, dim=1))
        return self.post_norm(feats)

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward on (B, ...) -> (move_logits, shoot_logits, value, aux_aim_logits, next_hidden)."""
        feat = self.encode_frame(obs)  # (B, d)
        h, next_hidden = self._run_rnn_step(feat, hidden)

        a_h = self.actor_mlp(h)
        c_h = self.critic_mlp(h)
        move_logits = self.move_head(a_h)
        shoot_logits = self.shoot_head(a_h)
        aux_aim_logits = self.aux_aim_head(a_h)
        value = self.value_head(c_h).squeeze(-1)
        return move_logits, shoot_logits, value, aux_aim_logits, next_hidden

    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        dones_seq: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequence forward on (B, T, ...) with per-step episode-reset hidden zeroing.

        dones_seq[b, t] == 1.0 indicates that step t starts a fresh episode (reset hidden BEFORE step t).
        Returns (move_logits, shoot_logits, values, aux_aim_logits) with leading shape (B, T, ...).
        """
        b, t = obs_seq["player"].shape[:2]
        flat_obs = {k: v.reshape(b * t, *v.shape[2:]) for k, v in obs_seq.items()}
        feats = self.encode_frame(flat_obs).reshape(b, t, self.config.hidden_dim)
        seq_h = self._run_rnn_sequence(feats, dones_seq, init_hidden)

        a_h = self.actor_mlp(seq_h)
        c_h = self.critic_mlp(seq_h)
        move_logits = self.move_head(a_h)
        shoot_logits = self.shoot_head(a_h)
        aux_aim_logits = self.aux_aim_head(a_h)
        values = self.value_head(c_h).squeeze(-1)
        return move_logits, shoot_logits, values, aux_aim_logits

    @torch.no_grad()
    def act(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or take greedy factored (move, shoot) actions + logp + value + next_hidden."""
        move_logits, shoot_logits, value, _aux, next_hidden = self.forward_step(obs, hidden)
        move_dist = Categorical(logits=move_logits.float())
        shoot_dist = Categorical(logits=shoot_logits.float())
        if deterministic:
            move = move_logits.argmax(dim=-1)
            shoot = shoot_logits.argmax(dim=-1)
        else:
            move = move_dist.sample()
            shoot = shoot_dist.sample()
        logp = move_dist.log_prob(move) + shoot_dist.log_prob(shoot)
        return move, shoot, logp, value.float(), next_hidden.float()

    def evaluate_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        dones_seq: torch.Tensor,
        init_hidden: torch.Tensor,
        moves: torch.Tensor,
        shoots: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate logp, entropy, values, and aux_aim_logits for a (B, T) rollout chunk."""
        move_logits, shoot_logits, values, aux_aim_logits = self.forward_sequence(
            obs_seq, dones_seq, init_hidden
        )
        move_dist = Categorical(logits=move_logits)
        shoot_dist = Categorical(logits=shoot_logits)
        logp = move_dist.log_prob(moves) + shoot_dist.log_prob(shoots)
        entropy = move_dist.entropy() + shoot_dist.entropy()
        return logp, entropy, values, aux_aim_logits

    def evaluate_sequence_with_nav(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        dones_seq: torch.Tensor,
        init_hidden: torch.Tensor,
        moves: torch.Tensor,
        shoots: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """M3 sequence evaluation also returning optional public-BFS aux_nav_logits."""
        b, t = obs_seq["player"].shape[:2]
        flat_obs = {k: v.reshape(b * t, *v.shape[2:]) for k, v in obs_seq.items()}
        feats = self.encode_frame(flat_obs).reshape(b, t, self.config.hidden_dim)
        seq_h = self._run_rnn_sequence(feats, dones_seq, init_hidden)

        a_h = self.actor_mlp(seq_h)
        c_h = self.critic_mlp(seq_h)
        move_logits = self.move_head(a_h)
        shoot_logits = self.shoot_head(a_h)
        aux_aim_logits = self.aux_aim_head(a_h)
        aux_nav_logits = self.aux_nav_head(a_h) if self.aux_nav_head is not None else None
        values = self.value_head(c_h).squeeze(-1)

        move_dist = Categorical(logits=move_logits.float())
        shoot_dist = Categorical(logits=shoot_logits.float())
        logp = move_dist.log_prob(moves) + shoot_dist.log_prob(shoots)
        entropy = move_dist.entropy() + shoot_dist.entropy()
        return (
            logp,
            entropy,
            values.float(),
            aux_aim_logits.float(),
            aux_nav_logits.float() if aux_nav_logits is not None else None,
        )
