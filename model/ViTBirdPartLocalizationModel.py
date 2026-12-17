"""ImageNet-pretrained ViT-B/16 with heads for CUB landmark localization."""

from __future__ import annotations

import torch
from torch import nn

from data.part_schema import PartSchema


class ViTBirdPartLocalizationModel(nn.Module):
    """Predict landmark coordinates and visibility from a cropped bird image.

    The Hugging Face ViT backbone is fine-tuned end-to-end. Outputs follow the
    same interface as ``BirdPartLocalizationModel`` so the existing losses,
    trainer, and evaluator can be reused.
    """

    def __init__(
        self,
        schema: PartSchema,
        pretrained_model_name: str = "google/vit-base-patch16-224-in21k",
        head_dropout: float = 0.1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        try:
            from transformers import ViTConfig, ViTModel
        except ImportError as error:
            raise ImportError(
                "The ViT localizer requires Hugging Face Transformers. Install it "
                "with `python -m pip install transformers`."
            ) from error

        if pretrained:
            self.backbone = ViTModel.from_pretrained(
                pretrained_model_name,
                add_pooling_layer=False,
            )
        else:
            # Used when restoring a fully fine-tuned local checkpoint.
            config = ViTConfig.from_pretrained(pretrained_model_name)
            self.backbone = ViTModel(config, add_pooling_layer=False)
        self.num_parts = schema.num_parts
        self.schema = schema
        hidden_size = self.backbone.config.hidden_size
        self.head_dropout = nn.Dropout(head_dropout)
        self.coordinate_head = nn.Linear(hidden_size, self.num_parts * 2)
        self.visibility_head = nn.Linear(hidden_size, self.num_parts)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Existing dataset transform produces ImageNet-normalized 224x224 RGB.
        cls_embedding = self.backbone(pixel_values=images).last_hidden_state[:, 0]
        features = self.head_dropout(cls_embedding)
        coordinates = self.coordinate_head(features)  # (batch, 2 * parts), pixels
        visibility = torch.sigmoid(self.visibility_head(features))
        return coordinates, visibility
