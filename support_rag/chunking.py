CHUNK_SIZE_IN_TOKENS = 400
OVERLAP_IN_TOKENS = 50


def split_into_chunks(articles, tokenizer):
    chunks = []
    step_size = CHUNK_SIZE_IN_TOKENS - OVERLAP_IN_TOKENS

    for article in articles:
        article_text = article["contents"]
        # Offsets let us cut the original text, since the E5 tokenizer lowercases everything.
        tokenized_article = tokenizer(
            article_text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        token_offsets = tokenized_article["offset_mapping"]

        for first_token in range(0, len(token_offsets), step_size):
            chunk_offsets = token_offsets[first_token:first_token + CHUNK_SIZE_IN_TOKENS]
            chunk_start = chunk_offsets[0][0]
            chunk_end = chunk_offsets[-1][1]
            chunk_text = article_text[chunk_start:chunk_end]
            if first_token > 0:
                # The text starts with the title, so only later chunks need to be told what they are about.
                chunk_text = f"{article['title']}\n{chunk_text}"
            chunks.append({"article_id": article["id"], "text": chunk_text})

            reached_end_of_article = first_token + CHUNK_SIZE_IN_TOKENS >= len(token_offsets)
            if reached_end_of_article:
                break

    return chunks
