import torch


# 6.5 swap the vocabulary-sized output head for a two-class one, and pick which
# layers are allowed to move during fine-tuning
# -> freeze everything first, then unfreeze the parts closest to the output;
#    the lower layers already hold general language structure and do not need
#    to change for this task
# -> emb_dim comes from the config rather than a literal 768, so the same
#    function works for the larger GPT-2 variants
def add_classification_head(model, emb_dim, num_classes=2):
    for param in model.parameters():
        param.requires_grad = False

    model.out_head = torch.nn.Linear(in_features=emb_dim, out_features=num_classes)
    # a fresh Linear comes with requires_grad True, so the new head is already
    # trainable without being named below

    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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

    # 6.5 the head swap
    print()
    print("out_head before:", model.out_head)
    print(f"trainable params before: {count_trainable(model):,}")

    torch.manual_seed(123)
    # seeded here, immediately before the new Linear is built, so its random
    # init matches the book's
    add_classification_head(model, BASE_CONFIG["emb_dim"], num_classes=2)

    print("out_head after :", model.out_head)
    print(f"trainable params after : {count_trainable(model):,}")

    # the model still takes token IDs the same way, only the output shape moved
    inputs = tokenizer.encode("Do you have time")
    inputs = torch.tensor(inputs).unsqueeze(0).to(device)
    print()
    print("Inputs:", inputs)
    print("Inputs dimensions:", inputs.shape)

    with torch.no_grad():
        outputs = model(inputs)
    print("Outputs:\n", outputs)
    print("Outputs dimensions:", outputs.shape)
    # one row per input token, two columns instead of 50257

    print("Last output token:", outputs[:, -1, :])
    # only the last row matters: causal attention means it is the only token
    # that has seen the whole sequence, so it carries the most information
