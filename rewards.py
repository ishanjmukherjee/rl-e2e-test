"""Toy reward functions for the end-to-end GRPO sanity check.

Both are deliberately trivial -- they exist to prove the gradient pipeline can
move the policy, not to measure capability. Each follows the TRL reward-function
signature: take a list of completions, return a list of float rewards.

Conversational prompts make TRL pass completions as message lists
([{"role": "assistant", "content": ...}]), so text is pulled out of the last
message before scoring; len()/iteration on the raw list would be wrong.
"""


def _text(completion):
    """Return the completion's text whether it is conversational or plain."""
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion


def brevity_reward(
    completions,
    **kwargs,
):
    """Shorter is better. Correctness is irrelevant."""
    return [-float(len(_text(c))) / 100.0 for c in completions]


def digit_density_reward(
    completions,
    **kwargs,
):
    """Higher fraction of digit characters is better, in [0, 1].

    Empty completions score 0 (no digits, and nothing to reward)."""
    rewards = []
    for c in completions:
        t = _text(c)
        if not t:
            rewards.append(0.0)
            continue
        rewards.append(sum(ch.isdigit() for ch in t) / len(t))
    return rewards
