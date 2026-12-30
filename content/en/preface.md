# Preface

This book starts with a receipt. We use the numbers on it to build our first neural network, then follow a sentence through a Transformer as it predicts the next word. We explore pretraining, fine-tuning and learning from preferences, and see how images and sound enter a language model. When it comes time to serve the model, we face a different question. How many people can use it at once with the GPU memory we have? That brings us to caching, quantization and request scheduling.

You can start with any of the 47 theory chapters or 109 engineering problems. Try <a href="#Q15">Q15</a>. You change a padding value from 99 to −99 and the output stays exactly the same. Does that prove attention ignored the padding? Think about what might still affect the denominator, then run the Python tests. For a closer look at where that denominator comes from, turn to <a href="#T13">Chapter 13</a>.

We had a little fun with the title. We asked language models to make two lists for each chapter and problem. What do you need to know to read it (Q)? What can it teach you (K)? Matching those lists gives you the knowledge map. The V is the page you’re reading.
