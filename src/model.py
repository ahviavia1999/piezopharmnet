"""PiezoPharmNet: Stereochemistry- & 3D-Multipole-Aware Symmetry-Breaking Mixture-of-Experts."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def mean_pool(x: torch.Tensor, membership: torch.Tensor, count: int) -> torch.Tensor:
    total = x.new_zeros((count, x.shape[-1])).index_add_(0, membership, x)
    sizes = torch.bincount(membership, minlength=count).clamp_min(1).to(x.dtype)
    return total / sizes[:, None]


def attention_pool(x: torch.Tensor, scores: torch.Tensor, membership: torch.Tensor, count: int) -> torch.Tensor:
    """Numerically stable graph-wise softmax attention pooling over atoms."""
    max_per_graph = x.new_full((count, 1), -1e9)
    max_per_graph.scatter_reduce_(0, membership[:, None], scores, reduce='amax', include_self=False)
    exp_scores = torch.exp((scores - max_per_graph[membership]).clamp(-20.0, 20.0))
    denom = x.new_zeros((count, 1)).index_add_(0, membership, exp_scores).clamp_min(1e-8)
    weights = exp_scores / denom[membership]
    return x.new_zeros((count, x.shape[-1])).index_add_(0, membership, x * weights)


def build_legal_transitions(edge_index: torch.Tensor, reverse_edge: torch.Tensor, num_atoms: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build directed bond-to-bond transition indices (k->u) -> (u->v) excluding immediate backtracking (v->u)."""
    if edge_index.numel() == 0:
        empty = edge_index.new_zeros((0,), dtype=torch.long)
        return empty, empty
    u_target = edge_index[1]
    u_source = edge_index[0]
    in_deg = torch.bincount(u_target, minlength=num_atoms)
    out_deg = torch.bincount(u_source, minlength=num_atoms)

    order_in = torch.argsort(u_target)
    order_out = torch.argsort(u_source)

    counts = in_deg * out_deg
    if int(counts.sum()) == 0:
        empty = edge_index.new_zeros((0,), dtype=torch.long)
        return empty, empty

    in_offsets = torch.cat([counts.new_zeros(1), torch.cumsum(in_deg, dim=0)])
    out_offsets = torch.cat([counts.new_zeros(1), torch.cumsum(out_deg, dim=0)])

    active_atoms = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
    src_list, dst_list = [], []
    for u in active_atoms.tolist():
        in_edges = order_in[in_offsets[u]:in_offsets[u + 1]]
        out_edges = order_out[out_offsets[u]:out_offsets[u + 1]]
        grid_in = in_edges.repeat_interleave(len(out_edges))
        grid_out = out_edges.repeat(len(in_edges))
        mask = grid_in != reverse_edge[grid_out]
        if mask.any():
            src_list.append(grid_in[mask])
            dst_list.append(grid_out[mask])

    if not src_list:
        empty = edge_index.new_zeros((0,), dtype=torch.long)
        return empty, empty
    return torch.cat(src_list, dim=0), torch.cat(dst_list, dim=0)


class ResidualMLPBlock(nn.Module):
    """Residual bottleneck MLP block with LayerNorm, SiLU, and Dropout for continuous physicochemical & 3D multipole features."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DirectedGraphBackbone(nn.Module):
    """4-layer 384-dim D-MPNN backbone with multi-scale readout, dual pooling (mean + gated attention), and bond-transition FiLM."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        width: int,
        depth: int,
        dropout: float,
        conditioned: bool = False,
        use_transition_film: bool = False,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.width = width
        self.depth = depth
        self.conditioned = conditioned
        self.use_transition_film = use_transition_film
        self.dropout = nn.Dropout(dropout)

        if conditioned:
            self.atom_encoder = nn.Linear(node_dim, width)
            self.message_init = nn.Linear(width + edge_dim, width, bias=False)
            self.atom_output = nn.Linear(width + width, width)
        else:
            self.input = nn.Linear(node_dim + edge_dim, width, bias=False)
            self.atom_output = nn.Linear(node_dim + width, width)

        self.message = nn.Linear(width, width, bias=False)
        # Learnable residual blend between depth-3 and depth-4 message states (starts at depth-3 equivalence!)
        self.deep_alpha = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        # Gated attention pooling residual on top of mean pooling (starts at 0 so initial state is exact mean pool)
        self.attn_scorer = nn.Sequential(nn.Linear(width, width // 4), nn.Tanh(), nn.Linear(width // 4, 1))
        self.attn_proj = nn.Linear(width, width)
        nn.init.zeros_(self.attn_proj.weight)
        nn.init.zeros_(self.attn_proj.bias)

        if use_transition_film:
            self.transition_conditioner = nn.Sequential(
                nn.Linear(2 * width + 2 * edge_dim, 96),
                nn.ReLU(),
                nn.Linear(96, 2 * width),
            )
            nn.init.zeros_(self.transition_conditioner[-1].weight)
            nn.init.zeros_(self.transition_conditioner[-1].bias)
            self.film_scale = 0.10

    @staticmethod
    def incoming(num_atoms: int, edge_index: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return messages.new_zeros((num_atoms, messages.shape[-1]))
        return messages.new_zeros((num_atoms, messages.shape[-1])).index_add_(0, edge_index[1], messages)

    def aggregate_neighbors(
        self,
        num_atoms: int,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        reverse_edge: torch.Tensor,
        messages: torch.Tensor,
        trans_src: torch.Tensor | None = None,
        trans_dst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inc = self.incoming(num_atoms, edge_index, messages)
        base_sum = inc[edge_index[0]] - messages[reverse_edge]
        if not self.use_transition_film or trans_src is None or trans_src.numel() == 0:
            return base_sum
        rel = torch.cat(
            [messages[trans_src], messages[trans_dst], edge_attr[trans_src], edge_attr[trans_dst]],
            dim=-1,
        )
        scale, shift = self.transition_conditioner(rel).tanh().chunk(2, dim=-1)
        corr = self.film_scale * (scale * messages[trans_src] + shift)
        return base_sum + messages.new_zeros(messages.shape).index_add_(0, trans_dst, corr)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        reverse_edge: torch.Tensor,
        membership: torch.Tensor,
        num_graphs: int,
        context_vec: torch.Tensor | None = None,
        trans_src: torch.Tensor | None = None,
        trans_dst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.conditioned:
            atom_input = self.atom_encoder(x)
            if context_vec is not None:
                atom_input = atom_input + context_vec[membership]
            initial = self.message_init(torch.cat([atom_input[edge_index[0]], edge_attr], dim=-1))
        else:
            atom_input = x
            initial = self.input(torch.cat([x[edge_index[0]], edge_attr], dim=-1))

        messages = torch.relu(initial)
        prev_messages = messages
        steps = max(2, self.depth - 1)
        for step in range(steps):
            prev_messages = messages
            neighbors = self.aggregate_neighbors(
                len(x), edge_index, edge_attr, reverse_edge, messages, trans_src, trans_dst
            )
            messages = self.dropout(torch.relu(initial + self.message(neighbors)))

        # Multi-scale message combination (depth-3 + weighted depth-4 capture long-range push-pull dipoles)
        if steps >= 3:
            w_deep = torch.sigmoid(self.deep_alpha)
            effective_messages = (1.0 - 0.3 * w_deep) * prev_messages + (0.3 * w_deep) * messages
        else:
            effective_messages = messages

        atoms = self.dropout(torch.relu(self.atom_output(
            torch.cat([atom_input, self.incoming(len(x), edge_index, effective_messages)], dim=-1)
        )))
        pooled_mean = mean_pool(atoms, membership, num_graphs)
        pooled_attn = attention_pool(atoms, self.attn_scorer(atoms), membership, num_graphs)
        return pooled_mean + self.attn_proj(pooled_attn)


class ConformerMultipoleEncoder(nn.Module):
    """Dedicated dual-channel encoder for 2D physicochemical descriptors (256D) and 3D conformer multipole + stereo features (192D)."""

    def __init__(
        self,
        d2d_dim: int,
        d3d_dim: int,
        stereo_dim: int,
        width: int,
        tabular_dim: int,
        multipole_dim: int,
        dropout: float,
        use_2d: bool = True,
        use_3d: bool = True,
        use_stereo: bool = True,
    ):
        super().__init__()
        self.use_2d = use_2d
        self.use_3d = use_3d
        self.use_stereo = use_stereo
        self.width = width
        self.tabular_dim = tabular_dim
        self.multipole_dim = multipole_dim

        # Channel A: 215-dim 2D descriptors -> 256-dim representation with residual refinement
        self.stem_2d = nn.Sequential(
            nn.Linear(max(1, d2d_dim), tabular_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualMLPBlock(tabular_dim, tabular_dim, dropout),
        )
        self.proj_2d_to_graph = nn.Sequential(
            nn.Linear(tabular_dim, width),
            nn.LayerNorm(width, elementwise_affine=False),
        )

        # Channel B: 24-dim 3D multipole/shape + 10-dim stereo/meso -> 192-dim representation with residual refinement
        self.stem_3d_stereo = nn.Sequential(
            nn.Linear(max(1, d3d_dim) + max(1, stereo_dim), multipole_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualMLPBlock(multipole_dim, multipole_dim, dropout),
        )
        self.proj_3d_to_graph = nn.Sequential(
            nn.Linear(multipole_dim, width),
            nn.LayerNorm(width, elementwise_affine=False),
        )

        self.alpha_2d = nn.Parameter(torch.tensor(0.015, dtype=torch.float32))
        self.alpha_3d = nn.Parameter(torch.tensor(0.015, dtype=torch.float32))

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d2d = batch['d2d'] if self.use_2d else torch.zeros_like(batch['d2d'])
        d3d = batch['d3d'] if self.use_3d else torch.zeros_like(batch['d3d'])
        stereo = batch['stereo_scaled'] if self.use_stereo else torch.zeros_like(batch['stereo_scaled'])

        h_2d = self.stem_2d(d2d) if self.use_2d else d2d.new_zeros((len(d2d), self.tabular_dim))
        h_3d = (
            self.stem_3d_stereo(torch.cat([d3d, stereo], dim=-1))
            if (self.use_3d or self.use_stereo)
            else d3d.new_zeros((len(d3d), self.multipole_dim))
        )

        ctx_2d = self.proj_2d_to_graph(h_2d) if self.use_2d else d2d.new_zeros((len(d2d), self.width))
        ctx_3d = (
            self.proj_3d_to_graph(h_3d)
            if (self.use_3d or self.use_stereo)
            else d3d.new_zeros((len(d3d), self.width))
        )
        context_vec = self.alpha_2d * ctx_2d + self.alpha_3d * ctx_3d
        return h_2d, h_3d, context_vec


class SymmetryBreakingMoE(nn.Module):
    """Feature-specialized Symmetry-Breaking Mixture-of-Experts with direct physical feature shortcuts and calibrated fusion."""

    def __init__(
        self,
        width: int,
        tabular_dim: int,
        multipole_dim: int,
        expert_dim: int,
        d2d_dim: int,
        d3d_dim: int,
        stereo_scaled_dim: int,
        stereo_raw_dim: int,
        router_hidden: int,
        graph_dropout: float,
        tabular_dropout: float,
        use_moe: bool = True,
        use_2d: bool = True,
        use_3d: bool = True,
        use_stereo: bool = True,
    ):
        super().__init__()
        self.use_moe = use_moe
        self.use_2d = use_2d
        self.use_3d = use_3d
        self.use_stereo = use_stereo

        # Stream 1 Readout: Pure 2D Topological Graph View (384 -> 384 -> 1)
        self.head_topo = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(graph_dropout),
            nn.Linear(width, 1),
        )

        # Stream 2 Readout: Stereo-3D Conditioned Graph View ([384 + 192] -> 384 -> 1)
        self.head_cond = nn.Sequential(
            nn.Linear(width + multipole_dim, width),
            nn.ReLU(),
            nn.Dropout(graph_dropout),
            nn.Linear(width, 1),
        )

        # Stream 3: Feature-Specialized Point-Group Symmetry-Breaking Experts
        base_tab_dim = tabular_dim + multipole_dim  # 256 + 192 = 448

        # Expert 1 (Chiral Sohncke Expert, 192D): receives base_tab + direct shortcut of stereo_scaled (10D) + d3d (24D)
        chiral_in = base_tab_dim + stereo_scaled_dim + d3d_dim
        self.expert_chiral = nn.Sequential(
            nn.Linear(chiral_in, expert_dim),
            nn.LayerNorm(expert_dim),
            nn.SiLU(),
            nn.Dropout(tabular_dropout),
            ResidualMLPBlock(expert_dim, expert_dim, tabular_dropout),
        )
        self.aux_sohncke = nn.Linear(expert_dim, 1)

        # Expert 2 (Achiral Polar Synthon Expert, 192D): receives base_tab + direct shortcut of 3D multipole/dipole d3d (24D)
        polar_in = base_tab_dim + d3d_dim
        self.expert_polar = nn.Sequential(
            nn.Linear(polar_in, expert_dim),
            nn.LayerNorm(expert_dim),
            nn.SiLU(),
            nn.Dropout(tabular_dropout),
            ResidualMLPBlock(expert_dim, expert_dim, tabular_dropout),
        )
        self.aux_polar = nn.Linear(expert_dim, 1)

        # Expert 3 (Multipolar & Steric Packing Expert, 192D): receives base_tab + direct shortcut of d3d + stereo_scaled
        multi_in = base_tab_dim + d3d_dim + stereo_scaled_dim
        self.expert_multipolar = nn.Sequential(
            nn.Linear(multi_in, expert_dim),
            nn.LayerNorm(expert_dim),
            nn.SiLU(),
            nn.Dropout(tabular_dropout),
            ResidualMLPBlock(expert_dim, expert_dim, tabular_dropout),
        )
        self.aux_achiral_pg = nn.Linear(expert_dim, 1)

        moe_total_dim = base_tab_dim + 3 * expert_dim
        self.head_moe_piezo = nn.Sequential(
            nn.Linear(moe_total_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(tabular_dropout),
            nn.Linear(width, 1),
        )
        self.aux_ratio = nn.Linear(moe_total_dim, 1)

        # Physics-informed compact router (48D hidden)
        router_in = 9 + stereo_raw_dim + d3d_dim
        self.router = nn.Sequential(
            nn.Linear(router_in, router_hidden),
            nn.Tanh(),
            nn.Linear(router_hidden, 3),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(
        self,
        h_topo: torch.Tensor,
        h_cond_graph: torch.Tensor,
        h_2d: torch.Tensor,
        h_3d: torch.Tensor,
        d3d: torch.Tensor,
        stereo_scaled: torch.Tensor,
        stereo_raw: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Stream 1: Pure 2D Topological Graph
        logit_topo = self.head_topo(h_topo).squeeze(-1)

        # Stream 2: Stereo-3D Conditioned Graph
        logit_cond = self.head_cond(torch.cat([h_cond_graph, h_3d], dim=-1)).squeeze(-1)

        # Stream 3: Feature-Specialized Symmetry-Breaking MoE
        t_d3d = d3d if self.use_3d else torch.zeros_like(d3d)
        t_st = stereo_scaled if self.use_stereo else torch.zeros_like(stereo_scaled)
        h_base = torch.cat([h_2d, h_3d], dim=-1)

        f_chiral = self.expert_chiral(torch.cat([h_base, t_st, t_d3d], dim=-1))
        f_polar = self.expert_polar(torch.cat([h_base, t_d3d], dim=-1))
        f_multi = self.expert_multipolar(torch.cat([h_base, t_d3d, t_st], dim=-1))

        logit_sohncke = self.aux_sohncke(f_chiral).squeeze(-1)
        logit_polar = self.aux_polar(f_polar).squeeze(-1)
        logit_achiral_pg = self.aux_achiral_pg(f_multi).squeeze(-1)

        f_cat = torch.cat([h_base, f_chiral, f_polar, f_multi], dim=-1)
        logit_moe_piezo = self.head_moe_piezo(f_cat).squeeze(-1)
        logit_ratio = self.aux_ratio(f_cat).squeeze(-1)

        if not self.use_moe:
            w = torch.full((len(h_topo), 2), 0.5, device=h_topo.device, dtype=h_topo.dtype)
            two_logits = torch.stack([logit_topo, logit_cond], dim=-1)
            log_w = torch.log(w)
            log_p = torch.logsumexp(log_w + F.logsigmoid(two_logits), dim=-1)
            log_q = torch.logsumexp(log_w + F.logsigmoid(-two_logits), dim=-1)
            return {
                'logits': log_p - log_q,
                'logit_topo': logit_topo,
                'logit_cond': logit_cond,
                'logit_moe_piezo': logit_moe_piezo,
                'logit_sohncke': logit_sohncke,
                'logit_polar': logit_polar,
                'logit_achiral_pg': logit_achiral_pg,
                'logit_ratio': logit_ratio,
                'expert_weights': torch.tensor([[0.5, 0.5, 0.0, 0.0]], device=h_topo.device).expand(len(h_topo), 4),
            }

        a, b, c = logit_topo.tanh(), logit_cond.tanh(), logit_moe_piezo.tanh()
        p_s, p_p, p_a = logit_sohncke.tanh(), logit_polar.tanh(), logit_achiral_pg.tanh()
        interaction = torch.stack(
            [a, b, c, (a - b).abs(), (b - c).abs(), a * b, p_s, p_p, p_a],
            dim=-1,
        )
        router_features = torch.cat([interaction, stereo_raw, t_d3d], dim=-1)
        weights = F.softmax(0.45 * self.router(router_features).tanh(), dim=-1)

        three_logits = torch.stack([logit_topo, logit_cond, logit_moe_piezo], dim=-1)
        log_w = torch.log(weights.clamp_min(1e-7))
        log_p = torch.logsumexp(log_w + F.logsigmoid(three_logits), dim=-1)
        log_q = torch.logsumexp(log_w + F.logsigmoid(-three_logits), dim=-1)
        fused_logit = log_p - log_q

        diag_weights = torch.cat([weights, torch.sigmoid(logit_polar).unsqueeze(-1)], dim=-1)

        return {
            'logits': fused_logit,
            'logit_topo': logit_topo,
            'logit_cond': logit_cond,
            'logit_moe_piezo': logit_moe_piezo,
            'logit_sohncke': logit_sohncke,
            'logit_polar': logit_polar,
            'logit_achiral_pg': logit_achiral_pg,
            'logit_ratio': logit_ratio,
            'expert_weights': diag_weights,
        }


class PiezoPharmNet(nn.Module):
    """Optimal Tri-Stream PiezoPharmNet (384D 4-layer Dual-Pooling Graphs + 256D/192D Residual Tabular/3D-Multipole MoE)."""

    def __init__(self, cfg: dict, d2d_dim: int, d3d_dim: int, stereo_scaled_dim: int, stereo_raw_dim: int):
        super().__init__()
        fcfg = cfg['features']
        mcfg = cfg['model']
        width = int(mcfg.get('hidden_dim', 384))
        tabular_dim = int(mcfg.get('tabular_dim', 256))
        multipole_dim = int(mcfg.get('multipole_dim', 192))
        expert_dim = int(mcfg.get('expert_dim', 192))
        depth = int(mcfg.get('depth', 4))
        graph_dropout = float(mcfg.get('dropout', 0.12))
        tab_dropout = float(mcfg.get('tabular_dropout', 0.20))

        self.use_stereo = bool(mcfg.get('use_stereo_graph', True))
        self.use_3d = bool(mcfg.get('use_3d_multipole', True))
        self.use_2d = bool(mcfg.get('use_2d_descriptors', True))
        self.use_moe = bool(mcfg.get('use_symmetry_moe', True))

        # Stream 1: Pure 2D Topological Graph Backbone (147 atom dims, 7 bond dims, 384 width, 4 depth)
        self.topo_backbone = DirectedGraphBackbone(
            node_dim=147,
            edge_dim=7,
            width=width,
            depth=depth,
            dropout=graph_dropout,
            conditioned=False,
            use_transition_film=False,
        )

        # Stream 2: Stereo-Aware & 3D/2D-Conditioned Graph Backbone with Bond-Transition FiLM
        self.multipole_encoder = ConformerMultipoleEncoder(
            d2d_dim=d2d_dim,
            d3d_dim=d3d_dim,
            stereo_dim=stereo_scaled_dim,
            width=width,
            tabular_dim=tabular_dim,
            multipole_dim=multipole_dim,
            dropout=tab_dropout,
            use_2d=self.use_2d,
            use_3d=self.use_3d,
            use_stereo=self.use_stereo,
        )
        self.stereo_cond_backbone = DirectedGraphBackbone(
            node_dim=int(fcfg['node_dim']),
            edge_dim=int(fcfg['edge_dim']),
            width=width,
            depth=depth,
            dropout=graph_dropout,
            conditioned=True,
            use_transition_film=True,
        )

        # Stream 3: Feature-Specialized Tabular + 3D Multipole Point-Group MoE & Router
        self.moe = SymmetryBreakingMoE(
            width=width,
            tabular_dim=tabular_dim,
            multipole_dim=multipole_dim,
            expert_dim=expert_dim,
            d2d_dim=d2d_dim,
            d3d_dim=d3d_dim,
            stereo_scaled_dim=stereo_scaled_dim,
            stereo_raw_dim=stereo_raw_dim,
            router_hidden=int(mcfg.get('router_hidden_dim', 48)),
            graph_dropout=graph_dropout,
            tabular_dropout=tab_dropout,
            use_moe=self.use_moe,
            use_2d=self.use_2d,
            use_3d=self.use_3d,
            use_stereo=self.use_stereo,
        )

    def forward_components(self, batch: dict) -> dict[str, torch.Tensor]:
        x_full = batch['x']
        e_full = batch['edge_attr']
        edges = batch['edge_index']
        rev = batch['reverse_edge']
        membership = batch['membership']
        num_graphs = int(batch['num_graphs'])

        # 1. Pure 2D topological graph encoding
        h_topo = self.topo_backbone(
            x=x_full[:, :147],
            edge_index=edges,
            edge_attr=e_full[:, :7],
            reverse_edge=rev,
            membership=membership,
            num_graphs=num_graphs,
            context_vec=None,
        )

        # 2. Multimodal 2D + 3D multipole + stereo context encoding
        h_2d, h_3d, context_vec = self.multipole_encoder(batch)

        if self.use_stereo:
            x_cond = x_full
            e_cond = e_full
        else:
            x_cond = x_full.clone()
            x_cond[:, 147:] = 0.0
            e_cond = e_full.clone()
            e_cond[:, 7:] = 0.0

        trans_src = batch.get('trans_src')
        trans_dst = batch.get('trans_dst')
        if trans_src is None or trans_dst is None:
            trans_src, trans_dst = build_legal_transitions(edges, rev, len(x_full))

        h_cond_graph = self.stereo_cond_backbone(
            x=x_cond,
            edge_index=edges,
            edge_attr=e_cond,
            reverse_edge=rev,
            membership=membership,
            num_graphs=num_graphs,
            context_vec=context_vec,
            trans_src=trans_src,
            trans_dst=trans_dst,
        )

        stereo_raw = batch['stereo_raw'] if self.use_stereo else torch.zeros_like(batch['stereo_raw'])

        return self.moe(
            h_topo=h_topo,
            h_cond_graph=h_cond_graph,
            h_2d=h_2d,
            h_3d=h_3d,
            d3d=batch['d3d'],
            stereo_scaled=batch['stereo_scaled'],
            stereo_raw=stereo_raw,
        )

    def forward(self, batch: dict) -> torch.Tensor:
        return self.forward_components(batch)['logits']
