"""Skip random draws only for storage-free checkpoint placeholders."""
from torch import nn


class _Meta:
    def reset_parameters(self):
        if not getattr(self.weight, "is_meta", False):
            super().reset_parameters()


class Embedding(_Meta, nn.Embedding):
    pass


class Linear(_Meta, nn.Linear):
    pass


class Conv1d(_Meta, nn.Conv1d):
    pass


class Conv2d(_Meta, nn.Conv2d):
    pass


class LayerNorm(_Meta, nn.LayerNorm):
    pass
