# Experiment Summary: `01_arch_shootout`

| Model | Total (M) | Active (M) | Mobile RAM (MB) | KV@1K (KB) | Tokens (M) | PPL@500K | Final Val PPL | Entity Recall PPL | Act Sparsity | Wt Zeros | PyTorch ARM tok/s | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ternawave_sparse_relu2` | 5.82 | 5.82 | 2.21 | 48.0 | 1.02 | 27.39 | **19.50** | 71.91 | 87.2% | 31.3% | 78.3 | 301 |
| `ternawave_gated_relu2` | 5.85 | 5.85 | 2.21 | 48.0 | 0.90 | 26.54 | **19.79** | 66.96 | 67.4% | 31.1% | 35.7 | 300 |
| `ternawave_cache_moe` | 8.21 | 4.66 | 2.86 | 48.0 | 0.87 | 26.20 | **20.36** | 78.05 | 78.8% | 31.4% | 31.0 | 300 |
| `ternawave_hybrid` | 5.85 | 5.85 | 2.21 | 48.0 | 0.88 | 27.48 | **20.71** | 76.90 | 0.0% | 31.0% | 34.8 | 300 |
| `ternawave_pure_wave` | 6.21 | 6.21 | 2.31 | 24.0 | 0.86 | 26.90 | **21.00** | 91.21 | 0.0% | 31.1% | 34.7 | 300 |
| `baseline_transformer_fp32` | 5.21 | 5.21 | 19.86 | 1536.0 | 1.16 | 37.70 | **22.89** | 94.28 | 0.0% | 0.0% | 83.8 | 300 |
| `ternawave_recursive` | 3.50 | 3.50 | 1.71 | 48.0 | 0.75 | 28.19 | **23.10** | 98.78 | 0.0% | 30.9% | 29.4 | 300 |
| `bitnet_transformer_158` | 5.22 | 5.22 | 2.05 | 1536.0 | 0.97 | 36.25 | **25.11** | 113.05 | 0.0% | 31.3% | 41.1 | 300 |
| `ternawave_hadamard` | 5.85 | 5.85 | 2.21 | 48.0 | 0.61 | 27.91 | **25.38** | 121.10 | 0.0% | 30.9% | 21.6 | 303 |

## Qualitative Generation Samples

### `baseline_transformer_fp32` (Final Val PPL: 22.89)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to play in the park. One day, Mia saw a big bird. He was scared of the bird. He was very happy. He thought it would do fun to keep the bird feel nice and dark. One day, Max and Max went to the park to the park. They saw a big dog named
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny cake. He was very sad and excited. He ran up to the end of the day. He looked everywhere with his paws and felt happy. He felt uncomfortable. They heard a big, red ball! They were very sad. Tom and Max did not want to do it. They were very happy and happy.

### `bitnet_transformer_158` (Final Val PPL: 25.11)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to explore a long, but she went to help her mom. They saw a pretty dress that was very cold because they were. One day, while she got to the park, she saw a big tree! He was always his friends because it was the best of friends. Lucy decided to hop the box
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny cake. The big house was full of toys, and the toys was very happy. Tim smiled and said, "You must play in the park and buy new friends. It will teach you to buy you warm and share my friends." Tim and Sue played all day long and played together every day.

### `ternawave_cache_moe` (Final Val PPL: 20.36)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily found a big, long box. She wanted to pick it high up and sing. But Amy was very sad. One day, a bird came over and saw the top near its beak. The tree was scared! "Aach is shiny!" she said, "Yes, but I can see that is inside."
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny box. He was very sad. He ran to the attic and said, "I will pick you all for Tim. I will make a new friend and you can play together." The cat hugged Tim about the toy. He put the box back from the box and gave it to Tim. Sue and Spot were very

### `ternawave_gated_relu2` (Final Val PPL: 19.79)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily was playing with a long day. One day, she met a small girl named Mia on a big box. She saw a big box in a shop. Mia was very happy. It was a lot of toys! Lily said, "No, Lily! It's a big red ball. It is magic. It
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny ball. The ball was not like other animals, but he did not know what to do. He looked for Tim's toy and asked, "What did you want?" His friend said, "Yes, let's play a ball!" Tom looked at Sue and said, "Yes, you will play with you and be

### `ternawave_hadamard` (Final Val PPL: 25.38)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to play in the park. One day, Mia saw a little bird. The bird asked, "Hi, can you make a moment?" Mia asked. "Yes, but it will not have a tree!" Lily said. "It's okay, I want to help you. It is so scary,"
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny cake. He was very excited and excited. He ran by the sand and saw a blue picture. Then, a girl named Sue saw a long stick. "Hi, can I have fun!" he said. Tom smiled. Spot looked, "Hello, I am my name!" Sam said, "Yes,

### `ternawave_hybrid` (Final Val PPL: 20.71)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to explore a long game. She went to her toy box and saw a little girl named Sue. Sue was a bit sad. Lily said, "Here I will paint my toy," she said. Her toy car was soft. She did not want to make the toy for her. She used her doll to
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny room. He was very sad and wanted to come there. Tim went to the kitchen and saw a blue bird. The bird was angry and wanted to find it. Tom picked it up, and saw the bird and wanted to help too. Max did not want to play with the ball. Max and Spot were very

### `ternawave_pure_wave` (Final Val PPL: 21.00)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily found her toy toy toy in her mom's mom. She was not miserable and wanted to touch the toys. She showed the spaghetti to the garden and asked, "What are you doing here?" Lily asked and she felt proud about the medicine. The moral of the story about the day together, they always listened to
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny box. She was very sad and wanted to see the music, but she stepped away. As she returned, she saw a loud noise. It flew off the pot and heard a funny voice. The guard was curious and sad. Lily looked at the egg and said, "That's wrong, Lily. We need

### `ternawave_recursive` (Final Val PPL: 23.10)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to explore a long day. She went to the park with her mom and dad, and they took a big tree. Lucy wanted to play with it, so she asked her mom. Lily and Mia played together every day. They played together every day, and they had fun too. And that is the best
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny hoop. The tree was not like other animals, so he wanted to go home. He was very excited. The bird said, "Thank you for my. I will be gentle. We can always laugh about the other things.  One day, a little girl named Tom went to the park with her mom

### `ternawave_sparse_relu2` (Final Val PPL: 19.50)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to play in the park. One day, Mia's mom told her he needed to make a nice toy. Mia went to the park with her mom and dad. She played with her toy car and she felt proud of her new toy. The sun was so happy, but Lily felt very busy.
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny ball. He was very sad. As Max walked, he saw a big box. The tree was blue and a blue ball. He wanted it and started to walk fast after the birds. They played with the ball and had many fun. Max did not like being scared of the ball because he could not fly.
