from unittest.mock import Mock

from reelgpt.train import distillation_ids


def test_distillation_excludes_context_and_masks_student_prompt():
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    tokenizer.encode.return_value = [4, 5]
    tokenizer.eos_token_id = 6

    ids, labels = distillation_ids(tokenizer, {"prompt": "Fresh prompt", "answer": "Teacher answer"}, 5)
    assert ids == [1, 2, 3, 4, 5]
    assert labels == [-100, -100, -100, 4, 5]
    assert tokenizer.apply_chat_template.call_args.args == ([
        {"role": "system", "content": "Respond to the user's message."},
        {"role": "user", "content": "Fresh prompt"},
    ],)
