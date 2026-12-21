# AI Works Lab

An interactive beginner project that shows how a small AI model learns from examples and makes a prediction.

## Try it

Open `index.html` in a modern browser. It runs locally and does not need an API key, server, or internet connection.

## What you can explore

1. Read the labelled training messages.
2. Add one more example and choose its label.
3. See which words now lean toward each label.
4. Enter a new message and inspect the model's guess, word evidence, and learned counts for each word.
5. Expand **Under the hood** for the learning steps.

## How this demo learns

This project uses a small **Naive Bayes** text classifier. It tokenizes messages into English words, counts how often each word appears in the `SPAM` and `NORMAL` examples, and applies Laplace smoothing so unseen words do not make a class score zero. For a new message, it combines the learned word likelihoods with the class frequency and compares the resulting scores.

The displayed percentages are normalized model scores for this toy dataset. They are not a guarantee that a prediction is correct. For each input word, the app shows the training counts for both labels and marks words it has not seen in the examples.

## Project files

- `index.html` — page structure
- `styles.css` — responsive visual design
- `app.js` — example data, training, scoring, and interactions

## Scope

This is a teaching demo, not a production spam filter. Its small English dataset is intentionally simple. It learns only from the examples in the page and does not use a large language model, cloud service, or external AI API.

## License

MIT. See [LICENSE](LICENSE).
