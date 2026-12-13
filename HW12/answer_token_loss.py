"""Compute adapter training loss without projecting ignored token positions."""
def answer_token_loss(llm, inputs_embeds, attention_mask, labels):
    """Compute causal loss at the positions predicting nonignored labels."""
    targets = labels[:, 1:]
    active = targets.ne(-100)
    if not active.any():
        raise ValueError("The batch has no next-token answer labels")
    hidden = llm.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                       use_cache=False, return_dict=True).last_hidden_state
    logits = llm.lm_head(hidden[:, :-1][active])
    return llm.loss_function(logits, labels=None, shift_labels=targets[active],
                             vocab_size=llm.config.vocab_size)

