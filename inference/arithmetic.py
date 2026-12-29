from utils.arithmeticcoding import compress_to_bit_list, decompress_from_bit_list


def prefix_bits(probabilities, labels, token_width, prefix_count):
    total = 0
    for stage in range(prefix_count):
        zeros = probabilities[stage][:, 0].float().cpu().tolist()
        bits = labels[stage].reshape(-1).int().cpu().tolist()
        if len(bits) != len(zeros) or len(bits) % token_width:
            raise ValueError(f"Invalid token dimensions at scale {stage}")

        for start in range(0, len(bits), token_width):
            token = bits[start : start + token_width]
            prob = zeros[start : start + token_width]
            coded = compress_to_bit_list(token, prob)
            if len(coded) < token_width:
                if list(decompress_from_bit_list(coded, token_width, prob)) != token:
                    raise RuntimeError(f"Arithmetic decoding failed at scale {stage}")
            total += 1 + min(len(coded), token_width)
    return total
