"""Offline B5u runtime. Run with the pinned experiments/gemma environment."""

import math
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoProcessor, GenerationConfig

from experiments.gemma.e01.run import GemmaChatTokenizer
from experiments.gemma.validate import save_state
from experiments.open_video.stage_b1_run import (
    enable_gc_if_required, inject_stage_b1_adapter, verify_stage_b1_trainables,
)
from experiments.open_video.stage_b3 import arm_spec
from experiments.phase2.train_eval import make_optimizer
from reelgpt.gemma_loss import gemma_causal_loss
from reelgpt.run import digest

ROOT = Path(__file__).resolve().parents[1]


class FrozenCPUProjection(torch.autograd.Function):
    """Keep the BF16 forward pass and accumulate input gradients in FP32 tiles."""

    @staticmethod
    def forward(ctx, inputs, weight):
        if weight.requires_grad:
            raise ValueError("CPU projection requires a frozen weight")
        ctx.save_for_backward(weight)
        return torch.nn.functional.linear(inputs, weight)

    @staticmethod
    def backward(ctx, gradient):
        weight, = ctx.saved_tensors
        flat = gradient.reshape(-1, weight.shape[0])
        result = torch.zeros(len(flat), weight.shape[1], dtype=torch.float32)
        for block, rows in zip(flat.split(4096, dim=1), weight.split(4096), strict=True):
            result.addmm_(block.float(), rows.float())
        return result.to(gradient.dtype).view(*gradient.shape[:-1], -1), None


class FrozenLinear(torch.nn.Linear):
    def forward(self, x):
        return FrozenCPUProjection.apply(x, self.weight)


class Gemma:
    def __init__(self, folder, recipe):
        for line in (ROOT / "infra/gemma/model.sha256").read_text().splitlines():
            expected, name = line.split()
            if digest(folder / name) != expected:
                raise ValueError(f"Incorrect pinned Gemma file: {name}")
        self.folder = folder
        self.recipe = recipe
        self.tokenizer = AutoProcessor.from_pretrained(folder, local_files_only=True).tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.model = None
        self.loaded = None

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def load(self, checkpoint, training=False):
        spec = arm_spec("B5u")
        if self.model is None:
            from transformers import AutoModelForMultimodalLM
            base, info = AutoModelForMultimodalLM.from_pretrained(
                self.folder, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="eager", output_loading_info=True,
            )
            if any(info.values()) or base.config.model_type != "gemma4":
                raise ValueError(f"Unexpected Gemma weights: {info}")
            base.requires_grad_(False).to(self.device)
            if training and self.device == "cpu":
                # Avoid strided BF16 backward on AVX2. Preserve the original
                # parameter objects, including the tied input and output weight.
                for name, layer in list(base.named_modules()):
                    if name != "lm_head" and not name.startswith("model.language_model."):
                        continue
                    if type(layer) is torch.nn.Linear and layer.bias is None:
                        fast = FrozenLinear(layer.in_features, layer.out_features, bias=False, device="meta")
                        fast.weight = layer.weight
                        base.set_submodule(name, fast)
            torch.manual_seed(self.recipe["seed"])
            self.model, _, _ = inject_stage_b1_adapter(base, spec, self.recipe["revision"])
            if training:
                enable_gc_if_required(self.model, base, spec)
        model = self.model
        if checkpoint is not None:
            state = load_file(checkpoint / "adapter_model.safetensors")
            result = set_peft_model_state_dict(model, state)
            if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
                raise ValueError("Incomplete B5u weights")
        elif self.loaded is not None:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if ".lora_B." in name:
                        param.zero_()
        self.loaded = checkpoint
        verify_stage_b1_trainables(model, spec)
        model.train(training)
        if training:
            self.optimizer = make_optimizer(model, self.recipe["lr"])
            if checkpoint:
                opt = torch.load(checkpoint / "optimizer.pt", weights_only=True, map_location="cpu")
                self.optimizer.load_state_dict(opt)
                rng = torch.load(checkpoint / "rng.pt", weights_only=True, map_location="cpu")
                torch.set_rng_state(rng["cpu"])
                if self.device == "cuda" and rng["cuda"] is not None:
                    torch.cuda.set_rng_state(rng["cuda"])

    def check(self, step):
        if len(self.optimizer.state) != 200:
            raise ValueError("Incomplete B5u optimizer")
        for param, state in self.optimizer.state.items():
            if state["step"].item() != step or not torch.isfinite(param).all():
                raise ValueError("Invalid adapter or optimizer cursor")
            for key in ("exp_avg", "exp_avg_sq"):
                if state[key].shape != param.shape or not torch.isfinite(state[key]).all():
                    raise ValueError("Invalid optimizer moments")

    def update(self, tokens, step):
        ids = [self.tokenizer.bos_token_id, *tokens, self.tokenizer.eos_token_id]
        inputs = torch.tensor([ids], device=self.device)
        labels = inputs.clone()
        labels[:, 0] = -100
        self.optimizer.zero_grad(set_to_none=True)
        loss = gemma_causal_loss(self.model, inputs, labels, chunk_tokens=512)
        if not math.isfinite(loss.item()):
            raise ValueError("Non-finite training loss")
        loss.backward()
        self.optimizer.step()
        self.check(step)
        return loss.item()

    def save(self, target, contract, step):
        save_state(self.model, self.optimizer, target, contract, step)

    @torch.inference_mode()
    def reply(self, messages, limit):
        tokenizer = GemmaChatTokenizer(self.tokenizer)
        ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": "Respond to the user's message."}, *messages],
            add_generation_prompt=True, tokenize=True, return_dict=False,
        )
        if len(ids) + limit > 4096:
            raise ValueError("Conversation too long. Reset with /reset or shorten the message.")
        inputs = torch.tensor([ids], device=self.device)
        config = GenerationConfig(
            max_new_tokens=limit, do_sample=False, use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
        )
        output = self.model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=config,
        )
        return tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).strip()
