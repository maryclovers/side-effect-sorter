# Side effect sorter

A drug safety team gets thousands of short notes about side effects, things like "rash" or "hypocalcemic tetany", and before anybody can count them each one has to go under the right part of the body. You could pay a big AI model to do it. I wanted to know if a small one that I train myself, on an ordinary computer, could do the same job.

It can. On 416 notes from real case reports the small one got 400 right and the big one got 394.

| | Right, out of 416 | Speed | Cost |
|---|---|---|---|
| Matching pieces of words, no AI model | 353 (85%) | instant | nothing |
| **My small model, fine-tuned** | **400 (96%)** | 3 seconds for all of them | nothing after 46 minutes of training |
| Claude Opus 5.6, just asked | 394 (95%) | not timed | about 6 cents, which is roughly $15 for 100,000 notes |

I would not say mine won. There are only 24 notes where one of them was right and the other was not, 15 to mine and 9 to the big one, and a gap like that comes up by chance about 3 times in 10. What I would say is that the small one is as good at this one job, it is quick, and nothing leaves the building, which matters when the notes are about patients.

![How each one did, by part of the body](figures/by_system.png)

## What it got wrong

All 16 of its mistakes are in [mistakes.csv](mistakes.csv). Some are just wrong. It put falls under muscles and bones, and diaphoresis, which is sweating, under brain and nerves.

Others made me look twice at the answer key. The list I marked against says cellulitis belongs to muscles and bones, and aseptic meningitis to the immune system. Plenty of people would argue with both. It also means my model had a home advantage, because it learned from the same list and picked up its habits, and the big model had to guess them.

## How it works

The notes to learn from are 19,342 names for signs and symptoms from the Human Phenotype Ontology, a free public list that says which part of the body each one belongs to. I sorted them into 12 parts of the body. The test notes come from somewhere else, the ADE corpus, which is side effects taken out of published case reports. If a side effect was in the test then I took it out of the training under every name it has, so "cataract" being in the test means "cloudy lens" is not in the training either.

I started from SapBERT, a small model that has already read a lot of medical writing, and used LoRA on it. LoRA leaves the model's own 110 million numbers alone and trains a small set of extra ones beside them, about 600,000 here, so half of one percent. That is why it ran in 46 minutes with no graphics card.

## When I would not bother

If you have 500 notes and no answer key, just ask the big model. It did this well with no training at all. Fine-tuning made sense here because the examples already existed and were free. If the job changed next month, say to 30 groups in place of 12, I would have to train mine again and the big one would only need a new sentence.

## What to know before trusting it

These are short clean names of side effects, one or two words each. Real reports are long and messy and have spelling mistakes, and I have not tested that. I also left out anything that belongs to two parts of the body, which makes it easier than the real job. A safety team would sort into MedDRA, and I used a free list because MedDRA needs a licence.

The big model answered all 416 in one go in a chat, before it was shown any of the answers. It had seen how many notes were in each group, which is a small hint that mine did not get. I did not time it, and the cost is my estimate from the [published price](https://platform.claude.com/docs/en/about-claude/pricing), so treat it as rough. Either model could also have read some of these case reports in its own training, and I have no way of checking.

## Run it

```bash
pip install -r requirements.txt
python data.py          # downloads both lists
python train.py         # about 46 minutes on 2 cores, no graphics card
python evaluate.py      # marks all three and draws the picture
python -m pytest
```

The big model's answers are saved in `big_model_answers.csv`, so you can mark them again without paying for anything.

Built by Clovers Akitoye with AI-assisted development. The training list is the [Human Phenotype Ontology](https://hpo.jax.org), version 2026-12-09. The test notes are from the [ADE corpus](https://doi.org/10.1016/j.jbi.2012.04.008) by Gurulingappa and colleagues. The starting model is [SapBERT](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext) from the Cambridge Language Technology Lab.
