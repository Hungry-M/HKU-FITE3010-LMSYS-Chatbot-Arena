"""Load only the Qwen3.5 text tower for a frozen NF4 preference classifier."""

from __future__ import annotations

from arena.data import LABEL_COLUMNS


def load_qwen_text(settings, **model_options):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    snapshot = settings.get("qwen_snapshot")
    source = snapshot or settings["model_id"]
    options = {"local_files_only": True} if snapshot else {"revision": settings["revision"]}
    config = AutoConfig.from_pretrained(source, trust_remote_code=False, **options).get_text_config()
    if config.model_type != "qwen3_5_text" or config.pad_token_id is None:
        raise ValueError("Expected a Qwen3.5 text configuration with a pad token")
    config.use_cache = False
    config.num_labels = len(LABEL_COLUMNS)
    config.id2label = dict(enumerate(LABEL_COLUMNS))
    config.label2id = {label: index for index, label in config.id2label.items()}
    # The published checkpoint stores text, vision, MTP and LM-head weights.
    # Load the text tower and check that all of its weights were recovered.
    backbone, loading = Qwen3_5TextModel.from_pretrained(
        source, config=config, key_mapping={r"^model\.language_model\.": ""},
        attn_implementation=settings["attention"], use_safetensors=True, output_loading_info=True,
        **options, **model_options,
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if loading.get(field):
            raise RuntimeError(f"Incomplete Qwen text checkpoint ({field}): {loading[field]}")
    prefixes = ("model.language_model.", "language_model.", "layers.", "embed_tokens.", "norm.")
    if any(key.startswith(prefixes) for key in loading["unexpected_keys"]):
        raise RuntimeError("Qwen checkpoint has unused text weights")
    backbone.name_or_path = settings["model_id"]
    return backbone


def load_qwen_base(settings, device, dtype, *, gradient_checkpointing):
    from transformers import BitsAndBytesConfig

    from arena.gemma4_qlora import TextPreferenceClassifier

    backbone = load_qwen_text(
        settings, dtype=dtype, device_map={"": device.index},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        ),
    )
    backbone.requires_grad_(False)
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return TextPreferenceClassifier(backbone)
