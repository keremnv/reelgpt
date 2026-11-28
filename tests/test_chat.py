from unittest.mock import Mock

import torch

from reelgpt.chat import reply


def test_reply_keeps_the_fixed_prompt_and_prints_only_the_continuation():
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    tokenizer.decode.return_value = " A triangle. "
    model = Mock()
    model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
    generation = object()

    assert reply(model, tokenizer, generation, "Name a shape with three sides.") == "A triangle."
    tokenizer.apply_chat_template.assert_called_once_with(
        [
            {"role": "system", "content": "Respond to the user's message."},
            {"role": "user", "content": "Name a shape with three sides."},
        ],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    tokens = tokenizer.decode.call_args.args[0]
    assert tokens.tolist() == [4, 5]
    assert tokenizer.decode.call_args.kwargs == {"skip_special_tokens": True}
