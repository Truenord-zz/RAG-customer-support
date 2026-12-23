from support_rag.data import load_articles, load_development_questions, load_final_test_questions

articles = load_articles()
development_questions = load_development_questions()
final_test_questions = load_final_test_questions()

known_article_ids = {article["id"] for article in articles}
print(f"{len(articles)} articles, {len(known_article_ids)} unique ids")

for name, questions in [("development", development_questions), ("final test", final_test_questions)]:
    questions_with_unknown_articles = 0
    for question in questions:
        if not set(question["article_ids"]) <= known_article_ids:
            questions_with_unknown_articles += 1
    print(f"{name}: {len(questions)} questions, {questions_with_unknown_articles} point to missing articles")

for question in development_questions[:10]:
    print("\nQUESTION:", question["question"])
    print("ANSWER:", question["answer"])
