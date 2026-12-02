"""Model-facing utilities used by standalone TRACE."""

import copy

import torch
import torch.nn as nn


class ModelAdapterMixin:
    """Adapt only visual LayerNorm affine parameters."""

    def forward_eval_logits(self, x, interpolate, save_weights=False):
        logits, _, _ = self.model(
            x,
            self.text_x[-1],
            True,
            vision_outputs=self.vision_outputs,
            interpolate=interpolate,
            vision_out_type="adaptive_weighted_mean",
            save_weights=save_weights,
        )
        return logits[0]

    def forward_adapt_logits(self, x, *, with_cls=False):
        text = self.text_x[:-1] if self.prompt_integration == "loss" else self.text_x[-1]
        outputs = self.model(
            x,
            text,
            True,
            interpolate=False,
            vision_outputs=self.vision_outputs,
            vision_out_type="mean",
            **({"return_cls_logits": True} if with_cls else {}),
        )
        return (outputs[0], outputs[3]) if with_cls else outputs[0]

    def extract_text_embeddings(self, class_names, prompts, average=True):
        text_features = []
        for class_name in class_names:
            texts = [p.format(class_name) for p in prompts]
            texts = self.tokenize(texts).to(self.device)
            class_embeddings = self.model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)
            if average:
                class_embeddings_avg = class_embeddings.mean(dim=0)
                class_embeddings_avg = (
                    class_embeddings_avg
                    / class_embeddings_avg.norm().clamp_min(1e-8)
                )
                class_embeddings = torch.cat(
                    [class_embeddings, class_embeddings_avg.unsqueeze(0)],
                    dim=0,
                )
            text_features.append(class_embeddings)
        return torch.stack(text_features, dim=1).to(self.device)

    @staticmethod
    def set_ln_grads(model):
        model.requires_grad_(False)
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)
        return model

    @staticmethod
    def collect_ln_params(model):
        params = []
        names = []
        for module_name, module in model.named_modules():
            if isinstance(module, nn.LayerNorm):
                for param_name, param in module.named_parameters():
                    if param_name in ["weight", "bias"]:
                        params.append(param)
                        names.append(f"visual.{module_name}.{param_name}")
        return params, names

    @staticmethod
    def copy_model_and_optimizer(model, optimizer):
        # Frozen CLIP weights are shared across episodes. Preserve trainable
        # parameters and persistent buffers, which a forward can update in place.
        buffers = dict(model.named_buffers())
        snapshot = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict(keep_vars=True).items()
            if tensor.requires_grad or name in buffers
        }
        return snapshot, copy.deepcopy(optimizer.state_dict())

    @staticmethod
    @torch.no_grad()
    def load_model_and_optimizer(
        model,
        optimizer,
        model_state,
        optimizer_state,
    ):
        for name, initial_value in model_state.items():
            module_name, _, key = name.rpartition(".")
            tensor = getattr(model.get_submodule(module_name), key)
            tensor.copy_(initial_value)
        optimizer.load_state_dict(optimizer_state)
