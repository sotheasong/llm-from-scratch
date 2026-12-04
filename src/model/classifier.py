import torch

# 6.5 onwards lives here. 6.4 below is the check that the pretrained model
# loaded correctly, and the demonstration that it cannot classify yet.


if __name__ == "__main__":
    import tiktoken

    from configs.classify import BASE_CONFIG, MODEL_SIZE
    from src.model.generate import (
        generate_text_simple,
        text_to_token_ids,
        token_ids_to_text,
    )
    from src.pretrained.load_openai import load_pretrained_gpt

    device = torch.device("cpu")
    tokenizer = tiktoken.get_encoding("gpt2")

    # 6.4 the same pretrained GPT-2 from 5.5, now as the starting point for
    # classification fine-tuning rather than as an end in itself
    model = load_pretrained_gpt(BASE_CONFIG, MODEL_SIZE, device)

    # does it still produce coherent text? if the weights went in wrong this
    # is where it shows, the same check that caught the missing ff layers in 5.5
    text_1 = "Every effort moves you"
    token_ids = generate_text_simple(
        model=model,
        idx=text_to_token_ids(text_1, tokenizer).to(device),
        max_new_tokens=15,
        context_size=BASE_CONFIG["context_length"],
    )
    print(token_ids_to_text(token_ids, tokenizer))

    # can it already classify spam if we just ask it? it cannot, it is only
    # pretrained and has had no instruction fine-tuning, so it carries on
    # repeating the prompt instead of answering it
    # -> this is the gap the classification head in 6.5 closes
    print()
    text_2 = (
        "Is the following text 'spam'? Answer with 'yes' or 'no':"
        " 'You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award.'"
    )
    token_ids = generate_text_simple(
        model=model,
        idx=text_to_token_ids(text_2, tokenizer).to(device),
        max_new_tokens=23,
        context_size=BASE_CONFIG["context_length"],
    )
    print(token_ids_to_text(token_ids, tokenizer))
