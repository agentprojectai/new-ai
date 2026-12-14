# Experiment Summary: `03_iterate_improve`

| Model | Total (M) | Active (M) | Mobile RAM (MB) | KV@1K (KB) | Tokens (M) | PPL@500K | Final Val PPL | Entity Recall PPL | Act Sparsity | Wt Zeros | PyTorch ARM tok/s | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_relu2_qat_anneal` | 5.82 | 5.82 | 2.21 | 48.0 | 1.02 | 27.50 | **19.19** | 65.94 | 90.9% | 31.5% | 83.2 | 301 |
| `v2_ctrl_relu2_lr3e3` | 5.82 | 5.82 | 2.21 | 48.0 | 0.90 | 27.45 | **20.93** | 81.77 | 86.3% | 31.2% | 37.8 | 300 |
| `v2_relu2_bitnet_lr5e3` | 5.82 | 5.82 | 2.21 | 48.0 | 0.89 | 28.15 | **21.13** | 82.74 | 89.6% | 31.4% | 35.9 | 301 |
| `v2_wavemix2_hybrid11` | 6.18 | 6.18 | 2.29 | 60.0 | 0.86 | 28.12 | **21.60** | 85.96 | 89.3% | 31.4% | 37.6 | 300 |
| `v2_wavemix2_bottleneck` | 6.28 | 6.28 | 2.32 | 48.0 | 0.85 | 27.88 | **21.88** | 91.29 | 90.0% | 31.4% | 36.5 | 300 |
| `v2_wavemix2_gated_relu2` | 6.18 | 6.18 | 2.30 | 48.0 | 0.72 | 27.06 | **22.77** | 83.31 | 69.6% | 31.1% | 29.4 | 300 |
| `v2_wavemix2_fast_moe` | 7.87 | 4.32 | 2.74 | 48.0 | 0.77 | 28.24 | **22.89** | 90.82 | 86.2% | 31.5% | 18.1 | 301 |
| `v2_wavemix2_scaled_384` | 15.06 | 15.06 | 4.85 | 100.0 | 0.38 | — | **30.08** | 144.41 | 83.8% | 31.2% | 38.0 | 300 |

## Qualitative Generation Samples

### `v2_ctrl_relu2_lr3e3` (Final Val PPL: 20.93)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily. She liked to dance in the park. Every day she would come to the park to make a nice party. One day, a shy little dog named Tom came to paint. He saw Lily and asked, "Why can I help you get the button?" The duck asked, "Yes, that is a big
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny ball. He was very sad and wanted to help. As they got to the house, they saw a big tree. The ball was just so big. Tom thought it would be fun to help the bird. He looked sad because he could not find out. Tom and the bird were stuck in the tree.

### `v2_relu2_bitnet_lr5e3` (Final Val PPL: 21.13)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily was three years old. She liked to play with her toy sword. They all played with her toys and had lots of fun. One day, Lily saw a big tree. The tree was shining and dark. Mia thought the wind was shiny. The sun was shining and the sky was bright. The sky was big
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny cake. The car was very nice. The kids liked the toys and wanted to touch it. Tom and Sue looked up to the park. They saw a big cat. The dog had a red ball! They played games and had a wonderful day. The cat laughed and said, "I will do you want to

### `v2_relu2_qat_anneal` (Final Val PPL: 19.19)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to play in the park. One day, Mia saw a big bird sitting on a big ball. The bird was so happy. Mia said, "I want to open the tree!" Lily and the bird became friends, and they played together. They played games and had fun. Tom was having so much fun
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny ball in the sky. He wanted to climb from the ball, but he was too busy. He looked for his ball up and felt happy. He felt happy with his ball. Tom went outside to play with his ball. He went to Max and his ball. He had fun playing with her ball and had fun

### `v2_wavemix2_bottleneck` (Final Val PPL: 21.88)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily went to her mom's mother. Mia wanted to help she said, "I can't touch my toys. I can't make your friends in a big forest!" Lily was very excited to see her and she felt very surprised. She thought she had been the truth and gave her friends. From that day on,
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny room. The big wind flew up and picked it up. Max was very happy and played all day long. The bird was so happy that they all had fun. After a few time, Max played with the toy all day. Spot and Max played together all day. In the morning, Max played with the toy

### `v2_wavemix2_fast_moe` (Final Val PPL: 22.89)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily went to the park to go home. As Mia was walking up her yard, Mia saw a big, red ball! Lucy wanted to play on the slide too. She was very excited to play and play with her friends. From then on, Lily and the ball were very happy. While they were playing,
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny box. The sky was a big piece of kids. Tim was sad and wanted to eat it. Tim decided to take the stick inside and play all day. But then, something unexpected happened. The box started to move! Luna went around the park and saw that was inside. Tim was sad and surprised. He

### `v2_wavemix2_gated_relu2` (Final Val PPL: 22.77)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to play in the park. Mia's mom to play with her friends and played with Amy. Lucy wore a big dog, and they both played in the park. One day, Lily saw a big tree near her house. The bird said, "I had a big red ball. It is a doll,"
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny cake. It was a toy that day. Max and Max were best friends. The toy was a big blue thing. They wanted to play and play and play with the toy. Tom went to the store with her mom. She went to Max and said, "Let's play together, Sue," Tom and they

### `v2_wavemix2_hybrid11` (Final Val PPL: 21.60)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily loved to play in the park. One day, Mia found a big red ball with pretty flowers on the swings. One day, Tom found a big slide near the house. But it will be a good friend! He can hear his friends get the ball, but it's not too dangerous. They tried to jump
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny room. He was very sad and wanted to help them find the big cake. So, he found a blue ball. Then, a new friend named Tim came over. He saw his toy red ball about the ball. Tim tried too fast, but he did not catch it. He said, "Don't worry

### `v2_wavemix2_scaled_384` (Final Val PPL: 30.08)
- **Prompt:** `Once upon a time, a little girl named Lily` -> Once upon a time, a little girl named Lily. Tim loved to dance in the park. They liked to play with the animals. One day, the bird was a big, red ball. Tom wanted to take his house with his friends. One day, she went to the yard with his friends. One day, Tim met a bird with a boy. They
- **Prompt:** `One sunny morning, Tom found a shiny` -> One sunny morning, Tom found a shiny cake. She was very excited that she went to the town to find his toys. He was free and thanked Tim's friends. The bird smiled and said, "Please after my ice toy tree, let's play with my toys." The boy did not know how to help. He was a very hard and they
