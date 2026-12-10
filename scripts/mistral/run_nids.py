"""
Mistral-based-NIDS inference (QLoRA adapter on mistralai/Mistral-7B-v0.1).

Classifies ONE network flow line into: normal | attacker | victim
using the exact Alpaca prompt the model was trained on.

Usage:
    python run_nids.py
    python run_nids.py --flow "Start Frame: ..., End Frame: ..., Source IP: ..., Duration: ..., Protocol: ..., Source Port: ..., Destination IP: ..., Destination Port: ..., Number of Packets: ..."
    python run_nids.py --file flows.jsonl          # jsonl with {"input": ..., "output": ...}
    python run_nids.py --no-4bit                    # disable 4-bit (needs more VRAM/RAM)
"""

import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "mistralai/Mistral-7B-v0.1"
ADAPTER = "daveydhruti/mistral-based-NIDS"

INSTRUCTION = "Check if the given traffic flow is normal or of an attacker or a victim"
LABELS = ["normal", "attacker", "victim"]

TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{flow}\n\n"
    "### Response:\n"
)

SAMPLE_FLOW = (
    "Start Frame: 2017-03-16T01:01:25.277000, End Frame: 2017-03-16T02:01:25.277000, "
    "Source IP: 192.168.220.16, Duration: 2.624, Protocol: 2, Source Port: 29, "
    "Destination IP: 9, Destination Port: 104, Number of Packets: 709"
)


def build_prompt(flow):
    return TEMPLATE.format(instruction=INSTRUCTION, flow=flow)


def load(use_4bit=True):
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {"device_map": "auto"}
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    kwargs["use_kernels"] = False
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    return tok, model


def classify(tok, model, flow):
    enc = tok(build_prompt(flow), return_tensors="pt")
    ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)

    scores = {}
    for label in LABELS:
        label_ids = tok.encode(label, add_special_tokens=False)
        total = 0.0
        cur_ids, cur_attn = ids, attn
        with torch.no_grad():
            for tid in label_ids:
                out = model(input_ids=cur_ids, attention_mask=cur_attn)
                logprobs = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
                total += logprobs[tid].item()
                cur_ids = torch.cat(
                    [cur_ids, torch.tensor([[tid]], device=cur_ids.device)], dim=-1
                )
                cur_attn = torch.cat(
                    [cur_attn, torch.ones((1, 1), device=cur_attn.device, dtype=cur_attn.dtype)],
                    dim=-1,
                )
        scores[label] = total / len(label_ids)

    best = max(scores, key=scores.get)
    return best, scores


def show(flow, label, scores):
    print("Flow:", flow)
    for name, val in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"  {name:9s} {val:+.4f}")
    print("Prediction:", label)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args()

    tok, model = load(use_4bit=not args.no_4bit)

    if args.flow:
        label, scores = classify(tok, model, args.flow)
        show(args.flow, label, scores)
        return

    if args.file:
        rows = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
        correct = 0
        graded = 0
        for row in rows:
            flow = row.get("input", "")
            gold = row.get("output")
            label, scores = classify(tok, model, flow)
            mark = ""
            if gold:
                graded += 1
                correct += int(label == gold)
                mark = "OK" if label == gold else f"MISS gold={gold}"
            print(f"{label:9s} {mark:20s} {flow[:70]}")
            print("  Scores: " + " | ".join(f"{name}: {val:+.4f}" for name, val in sorted(scores.items(), key=lambda kv: -kv[1])))
        if graded:
            print(f"\nAccuracy: {correct}/{graded} = {correct / graded:.1%}")
        return

    label, scores = classify(tok, model, SAMPLE_FLOW)
    show(SAMPLE_FLOW, label, scores)


if __name__ == "__main__":
    main()
