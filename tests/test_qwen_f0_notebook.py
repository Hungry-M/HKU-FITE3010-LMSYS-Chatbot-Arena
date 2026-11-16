import ast
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_qwen_notebook_embeds_the_pinned_sources_and_defaults_to_audit():
    document = json.loads((ROOT / "notebooks/train_qwen_9b_distill_f0.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in document["cells"]}
    assert 'MODE = "audit"' in cells["settings"]
    assert "GPU_COUNT = 1" in cells["settings"]
    for name in ("settings", "embedded-sources", "run"):
        compile(cells[name], name, "exec")
    files = ast.literal_eval(ast.parse(cells["embedded-sources"]).body[0].value)
    assert "src/arena/qwen_f0_model.py" in files and "src/arena/qwen_f0_cli.py" in files
    assert all((ROOT / path).read_text(encoding="utf-8") == text for path, text in files.items())


def test_qwen_text_loader_recovers_the_prefixed_text_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    from arena.qwen_f0_model import load_qwen_text

    config = Qwen3_5Config(text_config={
        "vocab_size": 128, "hidden_size": 64, "intermediate_size": 96,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "pad_token_id": 0,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
        "linear_num_key_heads": 2, "linear_num_value_heads": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                            "partial_rotary_factor": 1.0, "mrope_section": [3, 3, 2]},
    })
    original = Qwen3_5TextModel(config.get_text_config()).eval()
    saved = {f"model.language_model.{key}": value.detach().contiguous().clone()
             for key, value in original.state_dict().items()}
    saved["model.visual.placeholder"] = torch.ones(1)
    saved["lm_head.weight"] = torch.zeros(1)
    config.save_pretrained(tmp_path)
    save_file(saved, tmp_path / "model.safetensors")
    restored = load_qwen_text({
        "qwen_snapshot": str(tmp_path), "model_id": "test-qwen", "attention": "sdpa",
    }, dtype=torch.float32).eval()
    for name, parameter in original.state_dict().items():
        torch.testing.assert_close(parameter, restored.state_dict()[name], rtol=0, atol=0)
    tokens = torch.tensor([[3, 5, 7, 0], [2, 4, 8, 9]])
    with torch.no_grad():
        expect = original(input_ids=tokens, attention_mask=tokens.ne(0), use_cache=False).last_hidden_state
        actual = restored(input_ids=tokens, attention_mask=tokens.ne(0), use_cache=False).last_hidden_state
        single = restored(input_ids=tokens[:1, :3], use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, expect, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual[0, 2], single[0, 2], rtol=1e-5, atol=1e-6)
