"""
SAM-Affordance Head: converts SAM dense features + part prototype
into an affordance heatmap via two-stage cross-attention and
spatial decoding.

Architecture:
    1. Multi-level Feature Fusion  -- 4x SAM features (768d) -> fused (256d)
    2A. Part Prototype Injection   -- Cross-attend learnable queries to part proto
    2B. Visual Spatial Alignment   -- Cross-attend queries to SAM dense features
    3. Spatial Reconstruction      -- Reshape queries + transposed conv decoder
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SAMAffordanceHead(nn.Module):
    """
    Takes SAM multi-level features and a LOCATE part prototype vector,
    produces an affordance heatmap.

    Input:
        sam_features: list of 4 tensors, each [B, 768, 64, 64]
        part_proto:   [B, 384]  (LOCATE Object-part Prototype Vector)

    Output:
        affordance_heatmap: [B, 1, H_out, W_out] in [0, 1]
    """

    def __init__(
        self,
        aff_classes: int = 36,
        sam_embed_dim: int = 768,
        hidden_dim: int = 256,
        num_queries: int = 32,
        part_dim: int = 384,
    ):
        super().__init__()
        self.aff_classes = aff_classes
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries

        # ============================================================
        # Sub-module 1: Multi-level Feature Fusion
        # ============================================================
        # 4x 1x1 convs to project SAM features (768d) -> hidden_dim (256d)
        self.level_convs = nn.ModuleList([
            nn.Conv2d(sam_embed_dim, hidden_dim, kernel_size=1)
            for _ in range(4)
        ])
        # Learnable fusion weights [4] -> Softmax normalized
        self.fusion_weights = nn.Parameter(torch.ones(4))

        # ============================================================
        # Sub-module 2: Part Prototype Projection
        # ============================================================
        # LOCATE PartSelect output [B, 384] -> [B, hidden_dim]
        self.part_proj = nn.Linear(part_dim, hidden_dim)

        # ============================================================
        # Sub-module 3: Two-Stage Cross-Attention
        # ============================================================
        # Learnable queries [num_queries, hidden_dim]
        self.learnable_queries = nn.Parameter(
            torch.randn(num_queries, hidden_dim)
        )

        # Stage A: Queries <- Part Prototype (semantic injection)
        self.stage_a_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=8, batch_first=True
        )
        self.stage_a_norm = nn.LayerNorm(hidden_dim)

        # Stage B: Queries <- SAM Dense Features (spatial alignment)
        self.stage_b_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=8, batch_first=True
        )
        self.stage_b_norm = nn.LayerNorm(hidden_dim)

        # ============================================================
        # Sub-module 4: Spatial Reconstruction + Decoder
        # ============================================================
        # Query [B, 32, 256] -> [B, 32, 256] (MLP for refinement)
        self.query_to_spatial = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Progressive upsampling via transposed convolutions:
        #   [B, 256, 4, 8] -> [B, 256, 8, 16] -> [B, 256, 16, 32]
        self.decoder = nn.Sequential(
            # Layer 1: 2x upsample [B, 256, 4, 8] -> [B, 256, 8, 16]
            nn.ConvTranspose2d(
                hidden_dim, hidden_dim,
                kernel_size=4, stride=2, padding=1,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),

            # Layer 2: 2x upsample [B, 256, 8, 16] -> [B, 256, 16, 32]
            nn.ConvTranspose2d(
                hidden_dim, hidden_dim,
                kernel_size=4, stride=2, padding=1,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),

            # Final projection to single channel [B, 1, 16, 32]
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize learnable queries and projection layers."""
        nn.init.xavier_uniform_(self.learnable_queries)
        nn.init.xavier_uniform_(self.part_proj.weight)
        nn.init.zeros_(self.part_proj.bias)
        for conv in self.level_convs:
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(
        self,
        sam_features: list,
        part_proto: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            sam_features: list of 4 tensors, each [B, 768, 64, 64]
            part_proto:   [B, 384] from LOCATE PartSelect

        Returns:
            affordance_heatmap: [B, 1, H_out, W_out] values in [0, 1]
        """
        B = sam_features[0].shape[0]

        # ----------------------------------------------------------
        # Step 1: Multi-level Feature Fusion
        # ----------------------------------------------------------
        # Project each level: [B, 768, 64, 64] -> [B, 256, 64, 64]
        level_feats = []
        for i, feat in enumerate(sam_features):
            level_feats.append(self.level_convs[i](feat))

        # Softmax-weighted fusion -> [B, 256, 64, 64]
        alpha = F.softmax(self.fusion_weights, dim=0)  # [4]
        F_v = sum(alpha[i] * level_feats[i] for i in range(4))

        # ----------------------------------------------------------
        # Step 2A: Part Prototype Injection (Stage A)
        # ----------------------------------------------------------
        # Expand learnable queries: [32, 256] -> [B, 32, 256]
        queries = self.learnable_queries.unsqueeze(0).expand(B, -1, -1)

        # Project part prototype and add sequence dimension
        part_kv = self.part_proj(part_proto).unsqueeze(1)  # [B, 1, 256]

        # Cross-attention: Queries attend to Part Prototype
        part_attn_out, _ = self.stage_a_attn(queries, part_kv, part_kv)
        queries = self.stage_a_norm(queries + part_attn_out)  # [B, 32, 256]

        # ----------------------------------------------------------
        # Step 2B: Visual Spatial Alignment (Stage B)
        # ----------------------------------------------------------
        # Flatten SAM features: [B, 256, 64, 64] -> [B, 4096, 256]
        F_v_flat = F_v.flatten(2).permute(0, 2, 1)

        # Cross-attention: Queries attend to SAM dense features
        vis_attn_out, _ = self.stage_b_attn(queries, F_v_flat, F_v_flat)
        queries = self.stage_b_norm(queries + vis_attn_out)  # [B, 32, 256]

        # ----------------------------------------------------------
        # Step 3: Spatial Reconstruction + Decoding
        # ----------------------------------------------------------
        # Refine queries through MLP
        queries = self.query_to_spatial(queries)  # [B, 32, 256]

        # Reshape to 2D spatial: [B, 32, 256] -> [B, 256, 32] -> [B, 256, 4, 8]
        spatial_feat = queries.permute(0, 2, 1).view(B, self.hidden_dim, 4, 8)

        # Transposed convolution decoder -> [B, 1, 16, 32]
        logits = self.decoder(spatial_feat)

        # Sigmoid to [0, 1] range
        heatmap = torch.sigmoid(logits)

        return heatmap
