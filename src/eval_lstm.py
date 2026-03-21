import torch
import evaluate

def evaluate_rouge(model, dataloader, idx2word, word2idx, device, max_samples=500):
    model.eval()

    pad_idx=word2idx['<pad>']
    eos_idx = word2idx["<eos>"]
    bos_idx = word2idx["<bos>"]

    rouge=evaluate.load('rouge')

    predictions=[]
    references=[]
    examples=[]

    sample_count=0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs=inputs.to(device)
            targets=targets.to(device)
            for i in range(inputs.size(0)):
                if sample_count >=max_samples:
                    break
                input_seq = inputs[i]
                target_seq = targets[i]
                input_tokens = input_seq[input_seq != pad_idx].tolist()
                target_tokens = target_seq[target_seq != pad_idx].tolist()
                full_tokens = input_tokens + [target_tokens[-1]] if target_tokens else input_tokens
                text_tokens = [t for t in full_tokens if t not in (bos_idx, eos_idx, pad_idx)]
                if len(text_tokens) < 4:
                    continue
                split_point = len(text_tokens) * 3 // 4
                if split_point < 1:
                    split_point = 1
                num_to_generate = len(text_tokens) - split_point
                if num_to_generate < 1:
                    continue
                prefix_tokens = [bos_idx] + text_tokens[:split_point]
                reference_tokens = text_tokens[split_point:]
                prefix_tensor = torch.tensor([prefix_tokens], dtype=torch.long, device=device)
                generated = model.generate(
                    prefix_tensor,
                    max_new_tokens=num_to_generate,
                    eos_idx=eos_idx,
                )
                generated_tokens = generated[0].tolist()[len(prefix_tokens):]

                def decode(token_ids):
                    words = []
                    for t in token_ids:
                        if t in (pad_idx, bos_idx, eos_idx):
                            continue
                        words.append(idx2word.get(t, "<unk>"))
                    return " ".join(words)

                prefix_text = decode(prefix_tokens)
                generated_text = decode(generated_tokens)
                reference_text = decode(reference_tokens)

                if reference_text.strip() and generated_text.strip():
                    predictions.append(generated_text)
                    references.append(reference_text)
                if len(examples) < 10:
                    examples.append((prefix_text, generated_text, reference_text))
                sample_count += 1
                if sample_count >= max_samples:
                    break
    if predictions and references:
        scores = rouge.compute(
            predictions=predictions,
            references=references,
            rouge_types=["rouge1", "rouge2"],
        )
        metrics = {
            "rouge1": scores["rouge1"],
            "rouge2": scores["rouge2"],
            }
    else:
        metrics = {"rouge1": 0.0, "rouge2": 0.0}

    return metrics, examples
def print_examples(examples, n=5):

    print("\n" + "=" * 60)
    print("Примеры автодополнений:")
    print("=" * 60)
    for i, (prefix, generated, reference) in enumerate(examples[:n]):
        print(f"\n--- Пример {i+1} ---")
        print(f"  Prefix:     {prefix}")
        print(f"  Generated:  {generated}")
        print(f"  Reference:  {reference}")
    print("=" * 60)