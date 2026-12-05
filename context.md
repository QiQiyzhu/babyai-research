## **BabyAI — grounded language imitation**

| Research question: Can a language-conditioned imitation policy execute unseen instructions more reliably or with fewer demonstrations? |
| :---- |

| Platform | MiniGrid/BabyAI environments \+ PyTorch behavior cloning |
| :---- | :---- |
| **Required environment** | BabyAI-GoToLocalS6N3-v0 |
| **Fixed budget** | Generate up to 5,000 successful expert episodes. Train for at most 30 epochs with early stopping; 3 neural-network initialization seeds. Evaluate 300 unseen environment seeds per model. |

## **Required baseline reproduction**

1. Generate successful expert trajectories with \`minigrid.utils.baby\_ai\_bot.BabyAIBot\`. Split by environment seed so no trajectory from a test seed appears in training.

2. Encode the 7×7 image with a small CNN or MLP, the mission with a fixed vocabulary and average 32-dimensional word embeddings, and direction with a one-hot vector.

3. Concatenate the features, use one 128-unit hidden layer, and predict the seven discrete actions with cross-entropy loss.

4. Select the checkpoint using validation action accuracy only. Evaluate closed-loop task Success on unseen seeds; action accuracy alone is not the task metric.

**Illustrative course command**

python train\_babyai\_bc.py \--env-id BabyAI-GoToLocalS6N3-v0 \--demo-episodes 5000 \--epochs 30 \--seed 0

## **Choose one primary improvement**

1. Language encoder: replace average word embeddings with a GRU encoder or a small Transformer.

2. Cross-modal fusion: use FiLM or attention to condition visual features on the mission.

3. DAgger-lite: collect one additional round of states from the learned policy and label them with the BabyAI bot, within the same demonstration budget.

4. Curriculum: train first on \`BabyAI-GoToLocalS5N2-v0\`, then on S6N3, with a fixed total number of expert transitions.

5. Data efficiency: modify regularization or sampling and compare success using 20%, 50%, and 100% of the demonstration set.

*An equivalent modification is allowed only with written instructor approval. If you test several variants, designate one primary comparison and treat the rest as ablations.*

## **Required metrics and evidence**

| Measure | Required reporting |
| :---- | :---- |
| Primary metric | Closed-loop episode Success rate on unseen \`BabyAI-GoToLocalS6N3-v0\` seeds. |
| Secondary metrics | Mean return; median successful episode length; held-out action accuracy; Success on \`BabyAI-GoToLocalS7N4-v0\`; data efficiency. |
| Required evidence | Training/validation loss; three-seed Success comparison; mission-type breakdown; at least three language-grounding failure cases. |

## **Official starting points**

**GoToLocal environment:** [https\://minigrid.farama.org/environments/babyai/GoToLocal/](https://minigrid.farama.org/environments/babyai/GoToLocal/)

**BabyAI bot reference test:** [https\://github.com/Farama-Foundation/Minigrid/blob/main/tests/test\_baby\_ai\_bot.py](https://github.com/Farama-Foundation/Minigrid/blob/main/tests/test_baby_ai_bot.py)

**MiniGrid repository:** [https\://github.com/Farama-Foundation/Minigrid](https://github.com/Farama-Foundation/Minigrid)

