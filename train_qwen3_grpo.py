"""End-to-end GRPO sanity check: LoRA a Qwen3 model on a toy brevity reward.

The reward only rewards shorter completions, so a correctly wired GRPO + LoRA +
vLLM stack should drive completion length down (and reward up) within tens of
steps. GSM8K questions are used purely as realistic prompts -- correctness is
never scored. Thinking is disabled via the Qwen3 chat template.

Run one layer type at a time via --target; the run name encodes it so the wandb
project shows one curve per layer type.
"""

import argparse
import os

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from rewards import brevity_reward, digit_density_reward

MODEL = "Qwen/Qwen3-0.6B"

TARGET_MODULES = {
    "all": "all-linear",
    "q": ["q_proj"],
    "k": ["k_proj"],
    "v": ["v_proj"],
    "o": ["o_proj"],
    "gate": ["gate_proj"],
    "up": ["up_proj"],
    "down": ["down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
}


REWARDS = {
    "brevity": brevity_reward,
    "digit_density": digit_density_reward,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="all", choices=list(TARGET_MODULES))
    parser.add_argument("--reward", default="brevity", choices=list(REWARDS))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    os.environ.setdefault("WANDB_PROJECT", "qwen3-brevity-e2e")
    run_name = f"qwen3-{args.target}"
    if args.reward != "brevity":
        run_name += f"-{args.reward}"

    ds = load_dataset("openai/gsm8k", "main", split="train").select(range(512))
    ds = ds.map(
        lambda ex: {"prompt": [{"role": "user", "content": ex["question"]}]},
        remove_columns=ds.column_names,
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=TARGET_MODULES[args.target],
        task_type="CAUSAL_LM",
    )

    config = GRPOConfig(
        output_dir=f"/home/ubuntu/rl-e2e-test/out/{run_name}",
        run_name=run_name,
        per_device_train_batch_size=64,
        num_generations=8,
        gradient_accumulation_steps=1,
        max_completion_length=256,
        max_steps=args.steps,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
        chat_template_kwargs={"enable_thinking": False},
        log_completions=True,
        num_completions_to_print=8,
        report_to="wandb",
    )

    trainer = GRPOTrainer(
        model=MODEL,
        args=config,
        train_dataset=ds,
        reward_funcs=REWARDS[args.reward],
        peft_config=peft_config,
    )

    import torch

    print(f"DIAG: device={torch.cuda.get_device_name(0)}", flush=True)
    print(f"DIAG: target={args.target} modules={TARGET_MODULES[args.target]}", flush=True)
    print(f"DIAG: run_name={run_name} reward={args.reward} project={os.environ['WANDB_PROJECT']}", flush=True)
    print(f"DIAG: dataset_size={len(ds)}", flush=True)
    gen_batch = config.per_device_train_batch_size * config.gradient_accumulation_steps
    print(
        f"DIAG: gen_batch={gen_batch} num_generations={config.num_generations} "
        f"prompts_per_step={gen_batch // config.num_generations}",
        flush=True,
    )
    trainer.model.print_trainable_parameters()
    sample = trainer.processing_class.apply_chat_template(
        ds[0]["prompt"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(f"DIAG: sample rendered prompt tail:\n{sample[-200:]}", flush=True)

    print("TRAIN: starting", flush=True)
    trainer.train()
    print("TRAIN: completed OK", flush=True)


if __name__ == "__main__":
    main()
