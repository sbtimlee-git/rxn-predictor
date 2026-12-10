"""Stage 2 General-Purpose Yield Predictor using sagawa/ReactionT5v2-yield (ORD-pretrained)."""

from __future__ import annotations

from typing import Iterable
import numpy as np

DEFAULT_YIELD_TRANSFORMER_MODEL = "sagawa/ReactionT5v2-yield"


def _build_reaction_t5_yield_class():
    """Lazily construct the ReactionT5Yield PreTrainedModel class (avoids top-level torch import)."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, PreTrainedModel, T5ForConditionalGeneration

    class ReactionT5Yield(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.model = T5ForConditionalGeneration(config)
            self.model.resize_token_embeddings(self.config.vocab_size)
            self.fc1 = nn.Linear(self.config.hidden_size, self.config.hidden_size // 2)
            self.fc2 = nn.Linear(self.config.hidden_size, self.config.hidden_size // 2)
            self.fc3 = nn.Linear((self.config.hidden_size // 2) * 2, self.config.hidden_size)
            self.fc4 = nn.Linear(self.config.hidden_size, self.config.hidden_size)
            self.fc5 = nn.Linear(self.config.hidden_size, 1)
            self.post_init()

        def forward(self, inputs):
            encoder_outputs = self.model.encoder(**inputs)
            encoder_hidden_states = encoder_outputs[0]
            decoder_input_ids = torch.full(
                (inputs["input_ids"].size(0), 1),
                self.config.decoder_start_token_id,
                dtype=torch.long,
                device=inputs["input_ids"].device,
            )
            outputs = self.model.decoder(
                input_ids=decoder_input_ids,
                encoder_hidden_states=encoder_hidden_states,
            )
            last_hidden_states = outputs[0]
            output1 = self.fc1(last_hidden_states.view(-1, self.config.hidden_size))
            output2 = self.fc2(encoder_hidden_states[:, 0, :].view(-1, self.config.hidden_size))
            output = self.fc3(torch.hstack((output1, output2)))
            output = self.fc4(output)
            output = self.fc5(output)
            return output * 100.0

    return ReactionT5Yield


class ReactionT5YieldPredictor:
    """ORD-pretrained general-purpose organic yield predictor (sagawa/ReactionT5v2-yield).

    Supports arbitrary organic reactions outside narrow HTE cross-coupling domains.
    Can optionally run MC Dropout (`mc_samples > 1`) for epistemic uncertainty estimation.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_YIELD_TRANSFORMER_MODEL,
        device: str = "auto",
        mc_samples: int = 1,
        lazy_load: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device_spec = device
        self.mc_samples = max(1, mc_samples)
        self._tokenizer = None
        self._model = None
        self._device = None

        if not lazy_load:
            self._load()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _load(self) -> None:
        if self.is_loaded:
            return
        import torch
        from transformers import AutoTokenizer

        if self.device_spec == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device_spec

        model_cls = _build_reaction_t5_yield_class()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = model_cls.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    @staticmethod
    def format_reaction_smiles(rxn_smiles: str) -> str:
        """Convert standard `reactants>reagents>products` SMILES to ReactionT5v2-yield prompt."""
        parts = rxn_smiles.split(">")
        if len(parts) != 3:
            return f"REACTANT:{rxn_smiles}REAGENT: PRODUCT:"
        reactants, reagents, products = parts
        reagent_str = reagents if reagents else " "
        return f"REACTANT:{reactants}REAGENT:{reagent_str}PRODUCT:{products}"

    def predict(
        self,
        reaction_smiles: Iterable[str],
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_yield_pct, std_uncertainty_pct) arrays for Reaction SMILES."""
        import torch

        self._load()
        prompts = [self.format_reaction_smiles(r) for r in reaction_smiles]
        if not prompts:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        all_means: list[float] = []
        all_stds: list[float] = []

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            enc = self._tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self._device)

            if self.mc_samples > 1:
                self._model.train()
                samples = []
                with torch.no_grad():
                    for _ in range(self.mc_samples):
                        out = self._model(enc).squeeze(-1).detach().cpu().numpy()
                        samples.append(np.clip(out, 0.0, 100.0))
                self._model.eval()
                stacked = np.stack(samples, axis=0)
                all_means.extend(stacked.mean(axis=0).tolist())
                all_stds.extend(stacked.std(axis=0).tolist())
            else:
                self._model.eval()
                with torch.no_grad():
                    out = self._model(enc).squeeze(-1).detach().cpu().numpy()
                clipped = np.clip(out, 0.0, 100.0)
                all_means.extend(clipped.tolist())
                all_stds.extend([0.0] * len(clipped))

        return np.asarray(all_means, dtype=np.float32), np.asarray(all_stds, dtype=np.float32)
