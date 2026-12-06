# LLM checks

PSNR, SNR, and IoU do not say whether a language model decodes. A re-authored LM head can sit above 70 dB on a short prompt and still pick the wrong token, and a model can match every greedy token on that prompt and still never finish a turn. Gemma 3's recipe lost its stop token twice (#25, #259). A head that is dead above some id — one conversion matched 24 of 24 greedy tokens on short probes and never ended a turn, because the end-of-turn id lived past the live rows — looks the same.

Run these three checks, in order, on the float model and again after compression. Do them in Python against the fp32 Hugging Face model before spending time on device.

______________________________________________________________________

## Per-token greedy match against fp32

Score both models on the **same** prefix, the fp32 model's own tokens so far. One bad argmax then does not change the rest of the comparison, so the first mismatch is the bug.

`BaseForCausalLM.eager_step` (and the iOS override) returns logits shaped `[1, query_len, vocab]` and advances a cache. Feed the prompt once, then one token at a time. Compare argmax of the last row only.

```python
import torch


@torch.no_grad()
def greedy_matches(our_model, hf_model, prompt_ids: torch.Tensor, steps: int) -> int:
    """How many leading greedy tokens match. 0 means the prefill token already differs."""
    state = our_model.new_eager_state(dtype=torch.float32, device=prompt_ids.device)
    our_logits = our_model.eager_step(prompt_ids, state)
    hf_ids = prompt_ids
    matched = 0
    for _ in range(steps):
        hf_logits = hf_model(input_ids=hf_ids).logits[:, -1]
        if int(our_logits[0, -1].argmax()) != int(hf_logits[0].argmax()):
            return matched
        token = hf_logits.argmax(dim=-1, keepdim=True).to(prompt_ids.dtype)
        matched += 1
        hf_ids = torch.cat([hf_ids, token], dim=1)
        our_logits = our_model.eager_step(token, state)
    return matched
```

Require `greedy_matches(...) == steps` on several prompts, including one longer than a single sentence. Print the position and both ids at the first miss. A logit `assert_close` can pass on that same row: the argmax moves inside the tolerance.

On device, `llm-runner --sampling-strategy greedy` (or `--temperature 0`) is the same rule. With greedy decoding the runner's output is token for token what the model produces alone.

______________________________________________________________________

## A chat-templated turn that reaches EOS

The stop id is trained on the chat template, not on a raw string. Build one user turn with `apply_chat_template(..., add_generation_prompt=True)` and greedy-decode until an end-of-turn id appears, or until a cap (64 new tokens is enough to notice a model that never stops).

Collect every id the checkpoint treats as end of turn. `models/qwen3_5/export.py` (`_resolve_eos_token_ids`) reads them from the generation config, the tokenizer, and the model config, and a missing generation config is not a reason to drop the others:

- `GenerationConfig.eos_token_id`
- `tokenizer.eos_token_id`
- `config.eos_token_id` (this may be a list)

If the bundle's `metadata.json` has `language.eos_token_ids`, include those too. They are ids the tokenizer files do not always mark as turn-ending, such as Gemma 4's `<|tool_response>`. The runner already stops on the tokenizer eos id plus that list.

Fail the check when none of those ids appears before the cap. Then decode the text: a second user turn, or the same special token repeated, is not a finished reply.

A stop *string* that is not the whole prompt is a different path. `tokenizer.encode(text:)` adds the tokenizer's special tokens. Encode that string with `addSpecialTokens: false`.

______________________________________________________________________

## A task score after compression

Repeat the greedy check on the compressed weights. It will not be bit-exact. Record the first position that disagrees with fp32, and do not treat a green PSNR as a pass: the authoring skill's ">= 35 dB after 4-bit palettization" is a compression gate, not a decoding gate.

Then score a task the same way the model READMEs do. Perplexity on WikiText-2 via [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/README.md), with the fp32 Hugging Face model and the compressed Core AI model side by side. Chat models also want a small multiple-choice set (the HybridAgent README uses tinyMMLU, the 100-question MMLU subset). `coreai.llm.eval` does not run these yet: it exits with "Evaluation support is coming soon."

Put the two scores in the model's README next to each other, as `models/qwen3/README.md` does. A float export that does not match the Hugging Face baseline, or a compressed export whose greedy probe dies before EOS, is not ready to ship, whatever the PSNR says.
