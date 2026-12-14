"""Offline hardware and LoRA test. Does not fetch or impersonate pretrained weights."""
import argparse
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from environment import (ROOT, PINS, check_python, installed_versions, nvidia_info, cuda_limit,
                         preferred_device, resolve_device, summary)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def self_test(device):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import get_peft_model, LoraConfig, PeftModel

    # Run an actual operation; device availability alone is not enough.
    x = torch.ones(16, 16, device=device)
    if not torch.isfinite(x @ x).all().item():
        raise RuntimeError("设备矩阵运算失败。")
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=64, tie_word_embeddings=False,
                      bos_token_id=1, eos_token_id=2, pad_token_id=0)
    cfg._attn_implementation = "eager"

    def tiny():
        torch.manual_seed(42)
        return Qwen2ForCausalLM(cfg).to(device)

    model = get_peft_model(tiny(), LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8,
                           target_modules=["q_proj","v_proj"], bias="none"))
    trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name,_ in trainable):
        raise RuntimeError("可训练权重应只含 LoRA 参数。")
    ids = torch.tensor([[1, 10, 11, 12, 20, 21, 2]], dtype=torch.long, device=device)
    labels = ids.clone()
    labels[:, :4] = -100
    opt = torch.optim.AdamW([p for _,p in trainable], lr=.01)

    def output(m):
        m.eval()
        with torch.no_grad():
            return m(input_ids=ids, use_cache=False).logits.float().cpu().clone()

    original = output(model)
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    if not torch.isfinite(loss).item():
        raise RuntimeError("前向损失异常。")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for _,p in trainable], 1., error_if_nonfinite=True)
    if norm.item() <= 0:
        raise RuntimeError("没有检测到 LoRA 梯度。")
    opt.step()
    changed = output(model)
    diff = (changed-original).abs().max().item()
    if not diff > 1e-7:
        raise RuntimeError("梯度更新后模型输出没有变化。")
    with model.disable_adapter():
        torch.testing.assert_close(original, output(model), atol=1e-5, rtol=1e-4)
    with tempfile.TemporaryDirectory() as f:
        model.save_pretrained(f, safe_serialization=True, save_embedding_layers=False)
        if not (Path(f)/"adapter_model.safetensors").is_file():
            raise RuntimeError("没有找到适配器文件。")
        again = PeftModel.from_pretrained(tiny(), f, is_trainable=False)
        torch.testing.assert_close(changed, output(again), atol=1e-5, rtol=1e-4)
    return dict(loss=loss.item(), grad_norm=norm.item(), max_logit_delta=diff,
                adapter_reload=True, base_unchanged=True)


def check(device=None):
    check_python()
    versions=installed_versions()
    driver=cuda_limit(nvidia_info())
    print("系统",platform.system(),platform.machine(),"Python",platform.python_version())
    print("驱动报告的 CUDA 上限", ".".join(map(str,driver)) if driver else "未检出")
    print("当前依赖",json.dumps(versions, ensure_ascii=False))
    missing=[name for name,v in versions.items() if not v]
    if missing:
        raise RuntimeError("缺少 "+", ".join(missing)+"。先运行菜单 1，或 python lianmo.py setup。")
    mismatched=[k for k,v in versions.items() if v.split("+")[0]!=PINS[k]]
    if mismatched:
        print("注意，版本偏离项目基线", ", ".join(mismatched))
    dev=resolve_device(device or preferred_device())
    hardware=summary(dev)
    print("实际计算设备",json.dumps(hardware,ensure_ascii=False),flush=True)
    metrics=self_test(dev)
    print("PASS · 随机小网络的前向、反向、LoRA 更新、禁用还原和保存重载全部通过。")
    print(json.dumps(metrics,ensure_ascii=False))
    print("本项不下载预训练权重。请继续运行 smoke 检查真实 Qwen。")
    report=dict(status="PASS",hardware=hardware, versions=versions, test=metrics,
                python=platform.python_version(),driver_cuda_limit=driver)
    folder=Path(os.environ.get("LIANMO_RUNS",str(ROOT/"runs"))).expanduser().resolve()
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/"environment.json"
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("最近一次成功自检",target)
    return report


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",choices=("auto","cuda","cpu","mps"),default=preferred_device())
    try:
        check(ap.parse_args().device)
    except Exception as exc:
        print("FAIL ·",type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)
