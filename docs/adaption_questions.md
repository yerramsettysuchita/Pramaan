# Questions for Adaption (Discord)

**Posted on 17 Dec 2026 at 10:42 IST in the HackCulture #adaption-hackathon channel. Unanswered at release.**

The post asked whether `togethercomputer/Qwen3.5-4B` has the same weights as `Qwen/Qwen3.5-4B`, and how AutoScientist computes win rate and Gain. The text below is the longer version that we prepared beforehand.

---

**1. Is `togethercomputer/Qwen3.5-4B` an unmodified copy of `Qwen/Qwen3.5-4B`?**

We fine-tuned `Qwen/Qwen3.5-4B` with AutoScientist (SDK, LoRA). The downloaded adapter's `adapter_config.json` gives `base_model_name_or_path: togethercomputer/Qwen3.5-4B`. That repo returns HTTP 401 on Hugging Face for us, so we can't compare its weights.

We want to evaluate the adapter on exactly the weights it was trained on.

- Are the safetensors weights of `togethercomputer/Qwen3.5-4B` byte-identical to `Qwen/Qwen3.5-4B`? We compared against commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, with shard SHA-256 `26a93f06…` and `cb544bd9…`.
- If they aren't identical, what changed, and can we get read access to that repo?

The tokenizer and chat template shipped with the adapter differ slightly from Qwen's:
- 7 extra audio/TTS added tokens
- a pre-tokenizer regex using `\p{L}+` instead of `[\p{L}\p{M}]+`
- one `raise_exception` removed from the template

Are these the only changes?

---

**2. How are AutoScientist runs billed, and how is "Gain %" computed?**

- Is an AutoScientist training run billed separately from dataset augmentation? Our credit balance was the same before and after a completed run with augmentation set to 0 rows. Is training free, or does billing post later?
- How is the "Gain %" headline computed? Specifically:
  - Is it the judge win rate of the fine-tuned model against the base model?
  - On which held-out rows, and with which judge model and prompt?
  - Are ties counted?
  - For example, how does a best win rate of 0.2549 relate to the Gain % shown for the same experiment?

Thanks!
