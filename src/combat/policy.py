"""Factored-head (move 9 x shoot 5) recurrent Entity-Attention combat RL policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

import torch
from torch import nn
from torch.distributions import Categorical

from .obs_encoder import (
    ENTITY_KIND_BUCKETS,
    ENTITY_NUM_DIM,
    ENTITY_TYPE_BUCKETS,
    GOAL_DIM,
    LOCAL_CHANNELS,
    PLAYER_DIM,
    PREV_ACTION_DIM,
)

MOVE_CLASSES = 9
SHOOT_CLASSES = 5


@dataclass(frozen=True)
class PolicyConfig:
    hidden_dim: int = 256
    entity_dim: int = 96
    n_queries: int = 4
    n_attn_heads: int = 4
    use_gru: bool = True

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "hidden_dim": self.hidden_dim,
            "entity_dim": self.entity_dim,
            "n_queries": self.n_queries,
            "n_attn_heads": self.n_attn_heads,
            "use_gru": self.use_gru,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "PolicyConfig":
        return cls(
            hidden_dim=int(raw.get("hidden_dim", 256)),
            entity_dim=int(raw.get("entity_dim", 96)),
            n_queries=int(raw.get("n_queries", 4)),
            n_attn_heads=int(raw.get("n_attn_heads", 4)),
            use_gru=bool(raw.get("use_gru", True)),
        )


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class CombatPolicy(nn.Module):
    """L1 combat Actor-Critic with Entity Cross-Attention, 9x9 local CNN, optional GRU,
    factored move(9) + shoot(5) policy heads, and a public-geometry auxiliary aim head."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        d = self.config.hidden_dim
        ed = self.config.entity_dim
        nq = self.config.n_queries

        # Player + previous action + goal encoder
        self.player_enc = nn.Sequential(
            nn.Linear(PLAYER_DIM + PREV_ACTION_DIM + GOAL_DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        # Entity token encoder + player-conditioned multi-query attention
        self.type_emb = nn.Embedding(ENTITY_TYPE_BUCKETS, 24)
        self.kind_emb = nn.Embedding(ENTITY_KIND_BUCKETS, 12)
        self.entity_enc = nn.Sequential(
            nn.Linear(ENTITY_NUM_DIM + 24 + 12, ed),
            nn.LayerNorm(ed),
            nn.GELU(),
            nn.Linear(ed, ed),
            nn.LayerNorm(ed),
        )
        self.queries = nn.Parameter(torch.randn(nq, ed) * 0.02)
        self.player_to_query = nn.Linear(128, ed)
        self.null_entity = nn.Parameter(torch.zeros(1, 1, ed))
        self.entity_attn = nn.MultiheadAttention(
            embed_dim=ed,
            num_heads=self.config.n_attn_heads,
            dropout=0.0,
            batch_first=True,
        )

        # 9x9 player-centered local terrain CNN
        self.local_cnn = nn.Sequential(
            nn.Conv2d(LOCAL_CHANNELS, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),  # 9x9 -> 5x5
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        # Fusion -> temporal GRU -> Actor / Critic / Aux heads
        fused_in = 128 + nq * ed + 96
        self.fusion = nn.Sequential(
            nn.Linear(fused_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True) if self.config.use_gru else None
        self.post_norm = nn.LayerNorm(d)

        self.actor_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.critic_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())

        self.move_head = nn.Linear(d, MOVE_CLASSES)
        self.shoot_head = nn.Linear(d, SHOOT_CLASSES)
        self.aux_aim_head = nn.Linear(d, SHOOT_CLASSES)
        self.value_head = nn.Linear(d, 1)

        # Orthogonal init for stable PPO updates
        self.apply(lambda m: _ortho_init(m, gain=1.0))
        _ortho_init(self.move_head, gain=0.01)
        _ortho_init(self.shoot_head, gain=0.01)
        _ortho_init(self.aux_aim_head, gain=0.1)
        _ortho_init(self.value_head, gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.config.hidden_dim), dtype=torch.float32, device=device)

    def encode_frame(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Encode flat batch of frames (N, ...) -> (N, hidden_dim)."""
        player_in = torch.cat([obs["player"], obs["prev_action"], obs["goal"]], dim=-1)
        p_feat = self.player_enc(player_in)

        e_in = torch.cat(
            [
                obs["entities"],
                self.type_emb(obs["entity_type"]),
                self.kind_emb(obs["entity_kind"]),
            ],
            dim=-1,
        )
        e_tok = self.entity_enc(e_in)  # (N, M, ed)
        n = e_tok.shape[0]
        # Prepend learned null token so attention is always well-defined even with 0 entities
        null_tok = self.null_entity.expand(n, 1, -1)
        kv = torch.cat([null_tok, e_tok], dim=1)  # (N, M+1, ed)
        null_valid = torch.zeros((n, 1), dtype=torch.bool, device=kv.device)
        key_pad = torch.cat([null_valid, ~obs["entity_mask"].bool()], dim=1)

        q = self.queries.unsqueeze(0) + self.player_to_query(p_feat).unsqueeze(1)  # (N, nq, ed)
        e_summary, _ = self.entity_attn(q, kv, kv, key_padding_mask=key_pad, need_weights=False)

        l_feat = self.local_cnn(obs["local"])
        fused = self.fusion(torch.cat([p_feat, e_summary.flatten(1), l_feat], dim=-1))
        return fused

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        hidden: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward on (B, ...) -> (move_logits, shoot_logits, value, aux_aim_logits, next_hidden)."""
        feat = self.encode_frame(obs)  # (B, d)
        if self.gru is not None:
            if hidden is None:
                hidden = self.init_hidden(feat.shape[0], feat.device)
            out, next_hidden = self.gru(feat.unsqueeze(1), hidden)
            h = self.post_norm(out.squeeze(1))
        else:
            h = self.post_norm(feat)
            next_hidden = self.init_hidden(feat.shape[0], feat.device) if hidden is None else hidden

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

        if self.gru is not None:
            h = init_hidden  # (1, B, d)
            outputs = []
            for step in range(t):
                # Reset hidden state whenever a new episode begins at this step
                keep = (1.0 - dones_seq[:, step]).view(1, b, 1)
                h = h * keep
                out_t, h = self.gru(feats[:, step : step + 1, :], h)
                outputs.append(out_t)
            seq_h = self.post_norm(torch.cat(outputs, dim=1))
        else:
            seq_h = self.post_norm(feats)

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
        move_dist = Categorical(logits=move_logits)
        shoot_dist = Categorical(logits=shoot_logits)
        if deterministic:
            move = move_logits.argmax(dim=-1)
            shoot = shoot_logits.argmax(dim=-1)
        else:
            move = move_dist.sample()
            shoot = shoot_dist.sample()
        logp = move_dist.log_prob(move) + shoot_dist.log_prob(shoot)
        return move, shoot, logp, value, next_hidden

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
